"""Algorithm checks and audits against the actual short-run measurements."""
import ast
import copy
import json
from pathlib import Path
import random
import tempfile
import time
import unittest
import sys
import shutil
import subprocess
from unittest.mock import patch

import run_all

from common import (ROOT, SOURCE_NAMES, append_jsonl, digest, read_jsonl,
                    snapshot)
from task1_mc import radical_inverse, mc_kernel, reduce_mc
from task2_membw import memory_kernel, stride_for
from task3_serial_dom import merge_sort, reduce_features
from task4_nbody_weak import (SOFTENING_SQUARED, forces, initial_state,
                              particle_range, state_result)
from verify_gustafson import validate_measurement, validate_task, validate_usage, verify


class KernelTests(unittest.TestCase):
    def test_halton_known_values(self):
        self.assertEqual([radical_inverse(i, 2) for i in range(1, 5)],
                         [0.5, 0.25, 0.75, 0.125])

    def test_path_integral_reproducible_and_bounded(self):
        a = mc_kernel({"count": 32, "steps": 4}, 0)
        b = mc_kernel({"count": 32, "steps": 4}, 0)
        self.assertEqual(a, b)
        result = reduce_mc([a, b])
        self.assertEqual(result["count"], 64)
        self.assertGreater(result["integral_estimate"], 0)
        self.assertLess(result["integral_estimate"], 1)

    def test_stride_visits_every_element(self):
        for count in (1, 2, 7, 32, 100, 127, 2048):
            for seed in (0, 1, 9, 123456789):
                stride = stride_for(seed, count)
                self.assertEqual(len({(seed + i * stride) % count for i in range(count)}), count)

    def test_memory_state_reproducible(self):
        a = memory_kernel({"count": 127, "passes": 40}, 0)
        b = memory_kernel({"count": 127, "passes": 40}, 0)
        self.assertEqual(a["state_sha256"], b["state_sha256"])
        self.assertEqual(a["telemetry"]["nominal_read_write_bytes"], 127 * 40 * 16)
        self.assertNotEqual(a["state_sha256"], memory_kernel({"count": 127, "passes": 39}, 0)["state_sha256"])

    def test_merge_sort_and_collision_accounting(self):
        rng = random.Random(12)
        for size in (0, 1, 2, 3, 7, 31, 128, 1000):
            items = [(rng.randrange(10), rng.randrange(100)) for _ in range(size)]
            self.assertEqual(merge_sort(items), sorted(items))
        reduced = reduce_features([{"generated": 5, "candidates": [(1, 2), (1, 3), (1, 2), (2, 8), (1, 4)]}])
        self.assertEqual(reduced["unique_candidates"], 4)
        self.assertEqual(reduced["collision_pairs"], 3)

    def test_nbody_known_two_particle_force(self):
        from array import array
        acceleration = forces(array("d", [0, 0, 0, 1, 0, 0]), 2, 0, 2)
        expected = 0.5 / ((1 + SOFTENING_SQUARED) ** 1.5)
        self.assertAlmostEqual(acceleration[0], expected)
        self.assertAlmostEqual(acceleration[3], -expected)
        self.assertEqual(list(acceleration[1:3]), [0, 0])
        self.assertAlmostEqual(sum(acceleration), 0)

    def test_particle_partition_coverage(self):
        for count in (1, 2, 17, 24, 69):
            for p in (1, 2, 4, 8):
                self.assertEqual([i for w in range(p) for i in range(*particle_range(count, p, w))], list(range(count)))

    def test_state_hash_includes_velocities(self):
        positions, velocities = initial_state(10)
        first = state_result(positions, velocities, 10, 3)
        velocities[0] += 0.1
        self.assertNotEqual(first["state_sha256"], state_result(positions, velocities, 10, 3)["state_sha256"])


class AuditTests(unittest.TestCase):
    def test_git_startup_before_first_commit(self):
        if not shutil.which("git"):
            self.skipTest("Git is not installed")
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (".gitignore", ".gitattributes", "example.py"):
                (root / name).write_text("# test fixture\n", encoding="utf-8")
            with patch.object(run_all, "ROOT", root):
                run_all.git("init", "--initial-branch=main")
                run_all.git("config", "user.name", "Startup Test")
                run_all.git("config", "user.email", "test@example.invalid")
                self.assertFalse(run_all.has_staged_changes())
                run_all.git("add", "--", "example.py")
                self.assertTrue(run_all.has_staged_changes())
                run_all.git("reset", "--", "example.py")
                self.assertFalse(run_all.has_staged_changes())
                run_all.prepare_git()
                self.assertEqual(run_all.git("rev-list", "--count", "HEAD").strip(), "1")
                self.assertFalse(run_all.has_staged_changes())

    def test_git_errors_include_diagnostic(self):
        failed = subprocess.CompletedProcess([], 129, stdout="", stderr="example Git diagnostic")
        with patch("run_all.subprocess.run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "example Git diagnostic"):
                run_all.git("status")

    def test_real_resource_counters(self):
        before = snapshot()
        sum(i * i for i in range(1000000))
        after = snapshot()
        validate_usage(before, after, before["pid"], strict=True)
        self.assertGreater(after["process_cpu_s"], before["process_cpu_s"])

    def test_jsonl_chain_detects_changed_or_missing_record(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "chain.jsonl"
            append_jsonl(path, {"sample": 1})
            append_jsonl(path, {"sample": 2})
            self.assertEqual(len(read_jsonl(path)), 2)
            original = path.read_text(encoding="utf-8")
            path.write_text(original.replace('"sample":1', '"sample":9'), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash chain"):
                read_jsonl(path)
            path.write_text(original.splitlines()[1] + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash chain"):
                read_jsonl(path)

    def test_no_external_imports(self):
        project_paths = [ROOT / name for name in (*SOURCE_NAMES, "test_gustafson.py")]
        local = {path.stem for path in project_paths}
        allowed = sys.stdlib_module_names | local
        for path in project_paths:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
                for name in names:
                    self.assertIn(name.split(".")[0], allowed, f"External import in {path.name}: {name}")

    def test_audit_actual_smoke_trials(self):
        logs = ROOT / "smoke/logs"
        if not (logs / "task4.jsonl").exists():
            self.skipTest("Run run_all.py --smoke first")
        manifest = json.loads((logs / "manifest.json").read_text(encoding="utf-8"))
        for task in range(1, 5):
            rows = validate_task(logs, task, manifest, strict=False)
            bad = copy.deepcopy(rows[0])
            bad["alpha_p"] = 2.0
            with self.assertRaisesRegex(ValueError, "serial fraction"):
                validate_measurement(bad, False)
            bad = copy.deepcopy(rows[0])
            bad["output_sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                validate_measurement(bad, False)
            validate_measurement(rows[0], True)
        with self.assertRaisesRegex(ValueError, "Wrong verification profile"):
            verify(logs, smoke=False)

    def test_native_telemetry_requires_honest_counter_availability(self):
        before, after = snapshot(), snapshot()
        if sys.platform == "win32":
            after["ru_nvcsw"] = 0
            with self.assertRaisesRegex(ValueError, "unavailable POSIX"):
                validate_usage(before, after, before["pid"], True)
        else:
            after["ru_nvcsw"] = None
            with self.assertRaisesRegex(ValueError, "context-switch"):
                validate_usage(before, after, before["pid"], True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
