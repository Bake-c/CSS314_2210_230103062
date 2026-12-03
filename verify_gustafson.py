"""Audit real JSONL telemetry, N-body equality, runtime and chronological Git history."""
import argparse
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from common import (COUNTS, ROOT, digest, p_scaled, read_jsonl,
                    source_hashes)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(left, right):
    return math.isclose(left, right, rel_tol=1e-10, abs_tol=1e-12)


def validate_usage(before, after, pid, strict):
    for usage in (before, after):
        require(usage["pid"] == pid, "Resource snapshot PID mismatch")
        require(usage["ru_maxrss_bytes"] > 0, "Missing real peak RSS")
        require(usage["ru_user_s"] >= 0 and usage["ru_system_s"] >= 0, "Invalid CPU times")
        if strict:
            if usage["backend"] == "resource.getrusage":
                require(all(isinstance(usage[key], int) and usage[key] >= 0
                            for key in ("ru_nvcsw", "ru_nivcsw")), "Missing kernel context-switch counters")
                require(usage["unavailable_counters"] == [], "POSIX counters must be available")
            elif usage["backend"] == "Windows GetProcessTimes/GetProcessMemoryInfo":
                require(usage["ru_nvcsw"] is None and usage["ru_nivcsw"] is None and
                        usage["unavailable_counters"] == ["ru_nvcsw", "ru_nivcsw"],
                        "Windows must explicitly mark unavailable POSIX context-switch counters")
            else:
                raise ValueError("Unknown native telemetry backend")
    require(after["sample_perf_ns"] >= before["sample_perf_ns"], "Reversed resource timestamps")
    for key in ("ru_user_s", "ru_system_s", "process_cpu_s", "ru_maxrss_bytes"):
        require(after[key] >= before[key], f"Resource counter decreased: {key}")
    for key in ("ru_nvcsw", "ru_nivcsw"):
        if before[key] is not None and after[key] is not None:
            require(after[key] >= before[key], f"Context-switch counter decreased: {key}")


def validate_measurement(row, strict):
    p = row["p"]
    require(p in COUNTS, "Unexpected worker count")
    for field in ("T_setup_ns", "T_parallel_ns", "T_reduce_ns", "T_cleanup_ns", "wall_ns", "elapsed_ns"):
        require(type(row[field]) is int and row[field] >= 0, f"Invalid timing: {field}")
    require(row["T_setup_ns"] > 0 and row["T_parallel_ns"] > 0, "Missing setup/parallel timing")
    require(row["wall_ns"] == row["T_setup_ns"] + row["T_parallel_ns"] + row["T_reduce_ns"],
            "Phase times do not sum to wall time")
    require(row["elapsed_ns"] == row["wall_ns"] + row["T_cleanup_ns"], "Teardown timing mismatch")
    require(row["finished_perf_ns"] - row["started_perf_ns"] == row["elapsed_ns"], "Timer interval mismatch")
    real_elapsed = row["finished_unix_ns"] - row["started_unix_ns"]
    require(abs(real_elapsed - row["elapsed_ns"]) < 1e9, "UTC and monotonic elapsed times disagree")
    alpha = (row["T_setup_ns"] + row["T_reduce_ns"]) / row["wall_ns"]
    require(0 <= row["alpha_p"] <= 1 and near(row["alpha_p"], alpha), "Incorrect serial fraction")
    require(near(row["S_scaled"], p_scaled(p, alpha)), "Incorrect Gustafson speedup")
    require(row["output_sha256"] == digest(row["output"]), "Final-state digest mismatch")
    pids = row["worker_pids"]
    require(len(pids) == p and len(set(pids)) == p, "Expected p distinct worker PIDs")
    require(row["parent_pid"] not in pids, "Parent listed as a worker")
    require(sorted(item["pid"] for item in row["worker_initialization"]) == pids,
            "Missing worker startup snapshots")
    validate_usage(row["parent_usage_before"], row["parent_usage_after"], row["parent_pid"], strict)
    expected_jobs = p * row["workload"]["timesteps"] if row["task"] == 4 and row["mode"] == "ipc" else p
    require(len(row["workers"]) == expected_jobs, "Missing kernel measurements")
    worker_ids = set()
    for worker in row["workers"]:
        require(worker["pid"] in pids, "Kernel PID absent from the worker pool")
        require(0 <= worker["worker_id"] < p, "Invalid worker partition ID")
        worker_ids.add(worker["worker_id"])
        begin, end = worker["started_perf_ns"], worker["finished_perf_ns"]
        require(row["started_perf_ns"] <= begin <= end <= row["finished_perf_ns"], "Kernel ran outside trial")
        require(end - begin == worker["kernel_ns"], "Worker kernel timer mismatch")
        validate_usage(worker["usage_before"], worker["usage_after"], worker["pid"], strict)
    require(worker_ids == set(range(p)), "Missing worker partitions")


def validate_task(logs, task, manifest, strict):
    path = logs / f"task{task}.jsonl"
    rows = read_jsonl(path)
    config = json.loads((logs / f"task{task}.config.json").read_text(encoding="utf-8"))
    require(config["run_id"] == manifest["run_id"], "Wrong calibration run ID")
    repeats = 3 if task == 1 else 1 if task == 4 else 2
    modes = ("ipc", "shared") if task == 4 else ("default",)
    expected = {(mode, p, repeat) for mode in modes for p in COUNTS for repeat in range(1, repeats + 1)}
    observed = [(row["mode"], row["p"], row["repeat"]) for row in rows]
    observed_set = set(observed)
    require(len(observed) == len(observed_set) and expected <= observed_set,
            f"Task {task}: missing or duplicate trials")
    extras = observed_set - expected
    if task == 4 and extras:
        max_repeat = max(repeat for _, _, repeat in extras)
        allowed = {(mode, 1, repeat) for mode in modes for repeat in range(2, max_repeat + 1)}
        require(extras == allowed and strict, "Additional trials must be consecutive full-size IPC/shared pairs at p=1")
    else:
        require(not extras, f"Task {task}: unexpected trials")
    previous_end = 0
    for row in rows:
        require(row["kind"] == "trial" and row["task"] == task, f"Wrong task/kind in {path.name}")
        require(row["profile"] == manifest["profile"] and row["run_id"] == manifest["run_id"], "Mixed experiment profiles")
        require(row["machine_identity_sha256"] == manifest["machine_identity_sha256"], "Machine binding mismatch")
        require(row["source_hashes"] == manifest["source_hashes"], "Trial source fingerprint mismatch")
        require(row["telemetry_backend"] == manifest["telemetry_backend"] and
                row["unavailable_counters"] == manifest["unavailable_counters"], "Telemetry availability changed")
        require(row["started_unix_ns"] >= previous_end, "Trials overlap or are not chronological")
        previous_end = row["finished_unix_ns"]
        validate_measurement(row, strict)
        base, p, work = config["base"], row["p"], row["workload"]
        require(work["base"] == base, "Base workload changed within the experiment")
        if task != 4:
            require(near(work["work_ratio"], float(p)), "Incorrect linear workload scaling")
        if task == 1:
            require(work["total_samples"] == p * base and row["output"]["count"] == p * base, "Incorrect Monte Carlo sample count")
            require(work["path_steps"] == config["steps"], "Changed path length")
        elif task == 2:
            require(work["passes"] == 40 and work["total_elements"] == p * base, "Incorrect memory sweeps/workload")
            require(row["output"]["total_elements"] == p * base, "Incorrect memory output size")
            if strict and manifest["L2_bytes"]:
                require(base * 8 > manifest["L2_bytes"], "Working set does not exceed L2")
        elif task == 3:
            require(work["total_records"] == p * base and row["output"]["generated"] == p * base, "Incorrect candidate count")
            require(work["hash_rounds"] == config["rounds"], "Changed cryptographic workload")
        else:
            count = round(math.sqrt(p) * base)
            require(work["particles"] == count and row["output"]["particles"] == count,
                    "Incorrect sqrt(p)*N1 particle scaling")
            require(work["timesteps"] == config["steps"], "Changed N-body timestep count")
            require(near(work["work_ratio"], count * (count - 1) / (base * (base - 1))), "Incorrect N-body work ratio")
            require(work["pair_interactions"] == config["steps"] * count * (count - 1), "Incorrect interaction count")
            require(len(row["output"]["state_sha256"]) == 64, "Missing N-body state hash")
        baseline = next(r for r in rows if r["mode"] == row["mode"] and r["p"] == 1)
        require(row["baseline_wall_ns"] == baseline["wall_ns"] and
                near(row["E_weak"], baseline["wall_ns"] / row["wall_ns"]), "Incorrect weak efficiency")
    # All repeated deterministic trials must produce identical final states.
    for mode in modes:
        for p in COUNTS:
            matching = [row for row in rows if row["mode"] == mode and row["p"] == p]
            require(len({row["output_sha256"] for row in matching}) == 1, "Repeated-trial final states disagree")
    if task == 4:
        for p in COUNTS:
            pair = [row for row in rows if row["p"] == p]
            require(len({row["output_sha256"] for row in pair}) == 1, f"Task 4 IPC/shared mismatch at p={p}")
            require(len({row["output"]["state_sha256"] for row in pair}) == 1, "N-body raw state hashes disagree")
    if strict:
        calibration = read_jsonl(logs / f"task{task}.calibration.jsonl")
        require(bool(calibration), "Missing raw calibration measurements")
        for row in calibration:
            require(row["kind"] == "calibration" and row["task"] == task and row["p"] == 1,
                    "Invalid calibration record")
            require(row["run_id"] == manifest["run_id"] and row["profile"] == manifest["profile"] and
                    row["source_hashes"] == manifest["source_hashes"], "Wrong calibration provenance")
            validate_measurement(row, strict)
        accepted = calibration[-1]
        require(accepted["wall_ns"] == config["calibration_wall_ns"] and
                accepted["workload"]["base"] == config["base"], "Config is not bound to the final calibration")
        lower, upper = {1: (180, 210), 2: (135, 165), 3: (135, 165), 4: (144, 176)}[task]
        if manifest["profile"] == "FAST":
            lower, upper = 3, 8
        require(lower <= accepted["wall_ns"] / 1e9 <= upper, "Calibration duration outside target range")
        require(accepted["finished_unix_ns"] <= rows[0]["started_unix_ns"], "Trials precede calibration")
    return rows


def git(*args):
    result = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args], cwd=ROOT, text=True, encoding="utf-8",
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    require(result.returncode == 0, f"Git failed: {result.stderr.strip()}")
    return result.stdout


def audit_git(logs, tasks, require_runtime=True):
    entries = [line.split("\t") for line in git("log", "--reverse", "--format=%H%x09%ct").splitlines()]
    require(len(entries) >= 6, "Need at least six genuine chronological commits")
    stamps = [int(entry[1]) for entry in entries]
    require(stamps == sorted(stamps), "Git commit timestamps are not chronological")
    if require_runtime:
        require(stamps[-1] - stamps[0] >= 5700, "Git history does not span 95 minutes")
    tracked_sources = git("status", "--porcelain", "--", *source_hashes()).strip()
    require(not tracked_sources, "Measured source files have uncommitted changes")
    for task, rows in tasks.items():
        relative = (logs / f"task{task}.jsonl").relative_to(ROOT).as_posix()
        require(not git("status", "--porcelain", "--", relative).strip(), f"Uncommitted telemetry: {relative}")
        commits = git("log", "--reverse", "--format=%H%x09%ct", "--", relative).splitlines()
        require(bool(commits), f"No raw-log commit for Task {task}")
        previous_text = ""
        for entry in commits:
            commit, timestamp = entry.split("\t")
            content = git("show", f"{commit}:{relative}")
            require(content.startswith(previous_text), f"Task {task} telemetry was rewritten in Git history")
            previous_text = content
        require(previous_text == (logs / f"task{task}.jsonl").read_text(encoding="utf-8"), "Committed log differs from disk")
        last_commit_ns = int(commits[-1].split("\t")[1]) * 1_000_000_000
        require(last_commit_ns + 1_000_000_000 >= rows[-1]["finished_unix_ns"], "Log commit predates trial completion")
        if task < 4:
            next_calibration = read_jsonl(logs / f"task{task + 1}.calibration.jsonl")
            next_start = next_calibration[0]["started_unix_ns"]
            require(last_commit_ns <= next_start, f"Task {task} was not committed before the next task started")
    return len(entries), stamps[-1] - stamps[0]


def print_table(tasks):
    print("Median summary; T_p excludes teardown, alpha=(T_setup+T_reduce)/T_p.")
    print("E_weak uses the median p=1 time for the same task and exchange mode.")
    print("Task Mode     p W(p)/W1    T_p(s)    alpha_p     E_weak   S_scaled")
    print("---- ------- -- -------- ---------- ---------- ---------- ----------")
    for task, rows in tasks.items():
        modes = ("ipc", "shared") if task == 4 else ("default",)
        for mode in modes:
            baseline = statistics.median(r["wall_ns"] for r in rows if r["p"] == 1 and r["mode"] == mode)
            for p in COUNTS:
                group = [r for r in rows if r["p"] == p and r["mode"] == mode]
                wall = statistics.median(r["wall_ns"] for r in group)
                alpha = statistics.median(r["alpha_p"] for r in group)
                ratio = group[0]["workload"]["work_ratio"]
                print(f"{task:4d} {mode:7s} {p:2d} {ratio:8.4f} {wall/1e9:10.3f} "
                      f"{alpha:10.6f} {baseline/wall:10.6f} {p_scaled(p, alpha):10.6f}")
    print("N-body work ratios count N*(N-1) interactions, including sqrt(p) rounding.")
    print("Per-trial E_weak in JSONL uses the first p=1 trial; this table uses median baselines.")


def verify(logs, smoke=False, fast=False):
    manifest = json.loads((logs / "manifest.json").read_text(encoding="utf-8"))
    require(manifest["profile"] == ("SMOKE" if smoke else "FAST" if fast else "FULL"), "Wrong verification profile")
    require(manifest["source_hashes"] == source_hashes(), "Sources changed after measurement")
    tasks = {task: validate_task(logs, task, manifest, not smoke) for task in range(1, 5)}
    for task in range(1, 4):
        require(tasks[task][-1]["finished_unix_ns"] <= tasks[task + 1][0]["started_unix_ns"], "Tasks were not sequential")
    all_rows = [row for rows in tasks.values() for row in rows]
    total_s = sum(row["wall_ns"] for row in all_rows) / 1e9
    span_s = (all_rows[-1]["finished_unix_ns"] - all_rows[0]["started_unix_ns"]) / 1e9
    print("SMOKE CORRECTNESS CHECK - NOT A FULL EXPERIMENT" if smoke else
          "FAST EXPERIMENT - SHORT CALIBRATION, NO 95-MINUTE MINIMUM" if fast else "FULL GUSTAFSON EXPERIMENT AUDIT")
    print(f"Run: {manifest['run_id']} | {manifest['platform']} | Python {manifest['python']}")
    print(f"Trials: {len(all_rows)} | recorded T_p sum: {total_s:.3f}s | chronological span: {span_s:.3f}s")
    print_table(tasks)
    print("Task 4: all four IPC/SharedMemory final state SHA-256 pairs MATCH.")
    if smoke:
        print("PASS: correctness, telemetry structure, hash chains and workload scaling.")
        print("95-minute runtime, full calibration and Git submission gates were NOT applied.")
    else:
        if not fast:
            require(total_s >= 5700, "Recorded trial execution is below 5,700 seconds (calibration/idle time excluded)")
        require(span_s >= total_s - 1, "Recorded trial times exceed the chronological execution window")
        count, git_span = audit_git(logs, tasks, require_runtime=not fast)
        print(f"Git: {count} chronological commits spanning {git_span}s; per-task raw logs committed in sequence.")
        print("PASS: short calibration, all trial combinations, native telemetry and Git history." if fast else
              "PASS: full workloads, calibration, native telemetry, Git history and the 95-minute execution gate.")
        if fast:
            print("FAST uses smaller calibrated workloads and does not meet the PDF's original duration targets.")
    if manifest["unavailable_counters"]:
        print("Telemetry: Windows native CPU times and peak RSS; POSIX ru_nvcsw/ru_nivcsw unavailable (null).")
        print("This Windows run does not include the POSIX context-switch counters named in the PDF.")
    print("Hashes and timestamps detect inconsistencies; they are not proof against a malicious log author.")
    return tasks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--logs", type=Path)
    args = parser.parse_args(argv)
    if args.smoke and args.fast:
        parser.error("Choose --smoke or --fast")
    logs = (args.logs or ROOT / ("smoke/logs" if args.smoke else "fast_logs" if args.fast else "logs")).resolve()
    try:
        verify(logs, args.smoke, args.fast)
    except (ValueError, OSError, KeyError, TypeError, StopIteration) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
