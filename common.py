"""Shared, standard-library-only measurement and append-only JSONL helpers."""
from __future__ import annotations

import argparse
import ctypes
import getpass
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import struct
import time
import uuid
from concurrent.futures import ProcessPoolExecutor

try:
    import resource
except ImportError:  # Windows has no resource.getrusage.
    resource = None

ROOT = Path(__file__).resolve().parent
COUNTS = (1, 2, 4, 8)
MASK64 = (1 << 64) - 1
WORKER_CONTEXT = {}
SOURCE_NAMES = (
    "common.py", "task1_mc.py", "task2_membw.py", "task3_serial_dom.py",
    "task4_nbody_weak.py", "verify_gustafson.py", "run_all.py",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def source_hashes():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in SOURCE_NAMES}


def identity():
    hostname = os.uname().nodename if hasattr(os, "uname") else platform.node()
    try:
        username = os.getlogin()
    except OSError:
        username = getpass.getuser()
    return hostname, username


def worker_seed(worker_id):
    hostname, username = identity()
    return int(hashlib.sha256(
        f"{hostname}:{username}:{worker_id}".encode()).hexdigest(), 16)


def memory_available():
    """Actual available RAM in bytes, or None if the OS does not expose it."""
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (name, ctypes.c_ulonglong) for name in
                ("total", "available", "page_total", "page_available",
                 "virtual_total", "virtual_available", "extended")]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available
    try:
        entries = dict(line.split(":", 1) for line in
                       Path("/proc/meminfo").read_text().splitlines())
        return int(entries["MemAvailable"].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        return None


def cache_bytes(level):
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        call = kernel.GetLogicalProcessorInformationEx
        call.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        call.restype = ctypes.c_int
        length = ctypes.c_ulong()
        call(2, None, ctypes.byref(length))  # RelationCache
        if not length.value:
            raise ctypes.WinError(ctypes.get_last_error())
        buffer = ctypes.create_string_buffer(length.value)
        if not call(2, buffer, ctypes.byref(length)):
            raise ctypes.WinError(ctypes.get_last_error())
        offset, capacities = 0, []
        while offset < length.value:
            relationship, size = struct.unpack_from("<II", buffer.raw, offset)
            if size < 20 or offset + size > length.value:
                raise RuntimeError("Invalid Windows cache topology record")
            actual_level, _, _, capacity, _ = struct.unpack_from("<BBHII", buffer.raw, offset + 8)
            if relationship == 2 and actual_level == level:
                capacities.append(capacity)
            offset += size
        return max(capacities, default=0)
    capacities = []
    for entry in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
        try:
            if int((entry / "level").read_text()) != level:
                continue
            text = (entry / "size").read_text().strip().upper()
            multiplier = 1024 if text.endswith("K") else 1024 ** 2 if text.endswith("M") else 1
            capacities.append(int(text.rstrip("KM")) * multiplier)
        except (OSError, ValueError):
            pass
    return max(capacities, default=0)


def snapshot():
    """Real per-process counters. Unsupported counters remain null, never zeroed."""
    base = {"pid": os.getpid(), "sample_perf_ns": time.perf_counter_ns(),
            "process_cpu_s": time.process_time()}
    if resource is not None:
        usage = resource.getrusage(resource.RUSAGE_SELF)
        base.update(backend="resource.getrusage", ru_user_s=usage.ru_utime,
                    ru_system_s=usage.ru_stime,
                    ru_maxrss_bytes=int(usage.ru_maxrss * (1 if platform.system() == "Darwin" else 1024)),
                    ru_nvcsw=usage.ru_nvcsw, ru_nivcsw=usage.ru_nivcsw,
                    unavailable_counters=[])
    elif os.name == "nt":
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                 "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                 "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        handle = kernel.GetCurrentProcess()
        times = [wintypes.FILETIME() for _ in range(4)]
        kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [
            ctypes.POINTER(wintypes.FILETIME)] * 4
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            raise ctypes.WinError(ctypes.get_last_error())
        seconds = lambda ft: ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        base.update(backend="Windows GetProcessTimes/GetProcessMemoryInfo",
                    ru_user_s=seconds(times[3]), ru_system_s=seconds(times[2]),
                    ru_maxrss_bytes=int(counters.PeakWorkingSetSize),
                    ru_nvcsw=None, ru_nivcsw=None,
                    unavailable_counters=["ru_nvcsw", "ru_nivcsw"])
    else:
        raise RuntimeError("No supported OS resource counter backend")
    return base


def _initialize_worker(ready, gate, startup_queue, context):
    global WORKER_CONTEXT
    WORKER_CONTEXT = context or {}
    startup_queue.put(snapshot())
    ready.wait(timeout=180)
    if not gate.wait(timeout=180):
        raise TimeoutError("Parent did not release worker start gate")


def _worker_call(kernel, payload, worker_id):
    before = snapshot()
    started = time.perf_counter_ns()
    output = kernel(payload, worker_id)
    stopped = time.perf_counter_ns()
    after = snapshot()
    return {"worker_id": worker_id, "pid": os.getpid(),
            "started_perf_ns": started, "finished_perf_ns": stopped,
            "kernel_ns": stopped - started, "usage_before": before,
            "usage_after": after, "output": output}


def executor_trial(kernel, payloads, reducer, p, prepare=None):
    """Include process startup, IPC and parent reduction in T_p; teardown is separate.

    prepare() may allocate shared state and returns payloads, reducer, worker
    initializer context and a cleanup function. Allocation is counted in setup.
    """
    parent_before = snapshot()
    unix_start = time.time_ns()
    start = time.perf_counter_ns()
    ctx = mp.get_context("spawn")
    ready, gate, startup = ctx.Barrier(p + 1), ctx.Event(), ctx.Queue()
    context, cleanup, executor = {}, None, None
    try:
        if prepare is not None:
            payloads, reducer, context, cleanup = prepare(ctx)
        executor = ProcessPoolExecutor(max_workers=p, mp_context=ctx,
            initializer=_initialize_worker, initargs=(ready, gate, startup, context))
        futures = [executor.submit(_worker_call, kernel, payload, i)
                   for i, payload in enumerate(payloads)]
        ready.wait(timeout=180)
        initialized = [startup.get(timeout=30) for _ in range(p)]
        setup_end = time.perf_counter_ns()
        gate.set()
        workers = [future.result() for future in futures]
        parallel_end = time.perf_counter_ns()
        output = reducer([worker["output"] for worker in workers])
        output_sha = digest(output)
        reduce_end = time.perf_counter_ns()
    finally:
        gate.set()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        if cleanup is not None:
            cleanup()
        startup.close()
        startup.join_thread()
    finish = time.perf_counter_ns()
    for worker in workers:
        worker["result_summary"] = worker.pop("output").get("telemetry", {})
    return measurement(start, setup_end - start, parallel_end - setup_end,
        reduce_end - parallel_end, finish, unix_start, parent_before,
        initialized, workers, output, output_sha)


def measurement(start, setup_ns, parallel_ns, reduce_ns, finish, unix_start,
                parent_before, initialized, workers, output, output_sha):
    wall_ns = setup_ns + parallel_ns + reduce_ns
    return {
        "started_unix_ns": unix_start, "finished_unix_ns": time.time_ns(),
        "started_perf_ns": start, "finished_perf_ns": finish,
        "parent_pid": os.getpid(),
        "worker_pids": sorted(row["pid"] for row in initialized),
        "worker_initialization": initialized, "workers": workers,
        "parent_usage_before": parent_before, "parent_usage_after": snapshot(),
        "T_setup_ns": setup_ns, "T_parallel_ns": parallel_ns,
        "T_reduce_ns": reduce_ns, "wall_ns": wall_ns,
        "T_cleanup_ns": finish - start - wall_ns,
        "elapsed_ns": finish - start,
        "alpha_p": (setup_ns + reduce_ns) / wall_ns,
        "S_scaled": p_scaled(len(initialized), (setup_ns + reduce_ns) / wall_ns),
        "output": output, "output_sha256": output_sha,
    }


def p_scaled(p, alpha):
    return p - alpha * (p - 1)


def read_jsonl(path):
    if not path.exists():
        return []
    rows, previous = [], "0" * 64
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"{path}:{number}: blank record")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: incomplete/invalid JSON; preserve the file and inspect it") from exc
            claimed = row.get("record_sha256")
            content = {key: value for key, value in row.items() if key != "record_sha256"}
            if row.get("previous_record_sha256") != previous or digest(content) != claimed:
                raise ValueError(f"{path}:{number}: broken record hash chain")
            previous = claimed
            rows.append(row)
    return rows


def append_jsonl(path, row):
    existing = read_jsonl(path)
    row = dict(row)
    row["previous_record_sha256"] = existing[-1]["record_sha256"] if existing else "0" * 64
    row["record_sha256"] = digest(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(canonical(row).decode() + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    return row


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def arguments(task, argv=None):
    parser = argparse.ArgumentParser(description=f"Gustafson weak scaling, Task {task}")
    parser.add_argument("--smoke", action="store_true", help="Small correctness run; not a 95-minute experiment")
    parser.add_argument("--fast", action="store_true", help="Real calibrated trials with a five-second baseline; no 95-minute gate")
    parser.add_argument("--logs", type=Path)
    if task == 4:
        parser.add_argument("--ensure-runtime", action="store_true",
                            help="If needed, add real matched N-body trials to reach 5,700s overall")
    args = parser.parse_args(argv)
    if args.smoke and args.fast:
        parser.error("Choose --smoke or --fast")
    args.profile = "SMOKE" if args.smoke else "FAST" if args.fast else "FULL"
    args.logs = (args.logs or ROOT / ("smoke/logs" if args.smoke else "fast_logs" if args.fast else "logs")).resolve()
    args.logs.mkdir(parents=True, exist_ok=True)
    manifest_path = args.logs / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["profile"] != args.profile or manifest["source_hashes"] != source_hashes():
            raise ValueError("Profile/sources changed. Preserve the existing logs and use a new --logs directory.")
        if manifest["machine_identity_sha256"] != digest(identity()):
            raise ValueError("These logs belong to another machine/user")
    else:
        manifest = {"schema_version": 1, "run_id": str(uuid.uuid4()),
                    "profile": args.profile, "created_unix_ns": time.time_ns(),
                    "machine_identity_sha256": digest(identity()),
                    "source_hashes": source_hashes(), "platform": platform.platform(),
                    "python": platform.python_version(), "cpu_count": os.cpu_count(),
                    "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    "available_memory_bytes": memory_available(),
                    "L2_bytes": cache_bytes(2), "L3_bytes": cache_bytes(3),
                    "telemetry_backend": snapshot()["backend"],
                    "unavailable_counters": snapshot()["unavailable_counters"]}
        write_json(manifest_path, manifest)
    args.manifest = manifest
    return args


def log_trial(args, task, mode, p, repeat, workload, result, kind="trial"):
    row = dict(result, schema_version=1, run_id=args.manifest["run_id"],
               profile=args.profile, task=task, mode=mode, p=p, repeat=repeat,
               workload=workload, kind=kind,
               machine_identity_sha256=args.manifest["machine_identity_sha256"],
               source_hashes=args.manifest["source_hashes"],
               telemetry_backend=args.manifest["telemetry_backend"],
               unavailable_counters=args.manifest["unavailable_counters"])
    path = args.logs / f"task{task}{'.calibration' if kind != 'trial' else ''}.jsonl"
    if kind == "trial":
        baseline = next((r for r in read_jsonl(path) if r["mode"] == mode and r["p"] == 1), row)
        row["baseline_wall_ns"] = baseline["wall_ns"]
        row["E_weak"] = row["baseline_wall_ns"] / row["wall_ns"]
    saved = append_jsonl(path, row)
    print(f"Task {task} {kind:11s} {mode:7s} p={p} repeat={repeat} "
          f"T={row['wall_ns'] / 1e9:.3f}s alpha={row['alpha_p']:.5f} "
          f"SHA256={row['output_sha256'][:16]}", flush=True)
    return saved


def completed_trials(args, task):
    rows = read_jsonl(args.logs / f"task{task}.jsonl")
    if any(row["run_id"] != args.manifest["run_id"] for row in rows):
        raise ValueError("Mixed run IDs in task log")
    return {(row["mode"], row["p"], row["repeat"]): row for row in rows}


def calibrated_config(args, task, smoke_config, pilot_n, target_s, lower_s,
                      upper_s, trial_function, workload_function, exponent=1,
                      minimum=1, maximum=None, extra=None):
    if args.fast:
        target_s, lower_s, upper_s = 5, 3, 8
    path = args.logs / f"task{task}.config.json"
    if path.exists():
        config = json.loads(path.read_text(encoding="utf-8"))
        if config["run_id"] != args.manifest["run_id"]:
            raise ValueError("Calibration config run ID mismatch")
        return config
    if args.smoke:
        config = dict(smoke_config)
    else:
        n = max(minimum, pilot_n)
        if maximum is not None:
            n = min(maximum, n)
        if maximum is not None and maximum < minimum:
            raise RuntimeError("Insufficient available RAM for the required working set")
        for attempt in range(8):
            print(f"Task {task}: calibration attempt {attempt + 1}, base workload={n}", flush=True)
            result = trial_function(n)
            log_trial(args, task, "default" if task != 4 else "ipc", 1,
                      attempt + 1, workload_function(n), result, "calibration")
            seconds = result["wall_ns"] / 1e9
            if lower_s <= seconds <= upper_s:
                config = dict(extra or {}, base=n, calibration_wall_ns=result["wall_ns"],
                              target_s=target_s, accepted_range_s=[lower_s, upper_s])
                break
            # The pilot is startup-dominated; extrapolate its actual kernel time.
            denominator = result["T_parallel_ns"] / 1e9 if attempt == 0 else seconds
            proposed = max(minimum, round(n * (target_s / max(denominator, 1e-6)) ** (1 / exponent)))
            if maximum is not None:
                proposed = min(maximum, proposed)
            if proposed == n:
                raise RuntimeError("Cannot meet the calibration target within the memory/workload limits")
            n = proposed
        else:
            raise RuntimeError("Calibration did not converge; inspect real calibration timings and rerun")
    config.update(run_id=args.manifest["run_id"], profile=args.profile, task=task)
    write_json(path, config)
    return config
