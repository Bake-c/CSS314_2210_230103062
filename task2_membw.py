"""Task 2: private uint64 buffers, 40 full-coverage pseudo-random stride sweeps."""
from array import array
import hashlib
import math
import multiprocessing as mp
import time

from common import (COUNTS, MASK64, arguments, cache_bytes, calibrated_config,
                    completed_trials, executor_trial, log_trial,
                    memory_available, worker_seed)

PASSES = 40
MULTIPLIER = 6364136223846793005


def stride_for(seed, count):
    stride = (seed % count) or 1
    while math.gcd(stride, count) != 1:
        stride = (stride + 1) % count or 1
    return stride


def memory_kernel(payload, worker_id):
    count, passes = payload["count"], payload["passes"]
    seed = worker_seed(worker_id) & MASK64
    start = time.perf_counter_ns()
    values = array("Q", [seed]) * count
    if values.itemsize != 8:
        raise RuntimeError("array('Q') must contain 64-bit elements")
    allocated = time.perf_counter_ns()
    state = seed
    for sweep in range(passes):
        state = (state * MULTIPLIER + 1442695040888963407) & MASK64
        stride = stride_for(state, count)
        index = (state >> 17) % count
        for _ in range(count):
            old = values[index]
            values[index] = ((old ^ (old >> 29) ^ index) * MULTIPLIER + sweep + 1) & MASK64
            index += stride
            if index >= count:
                index -= count
    transformed = time.perf_counter_ns()
    state_sha = hashlib.sha256(memoryview(values).cast("B")).hexdigest()
    stopped = time.perf_counter_ns()
    nominal_bytes = count * passes * 16
    return {"count": count, "state_sha256": state_sha,
            "telemetry": {"elements": count, "private_buffer_bytes": count * 8,
                          "passes": passes, "allocation_ns": allocated - start,
                          "transform_ns": transformed - allocated,
                          "digest_ns": stopped - transformed,
                          "nominal_read_write_bytes": nominal_bytes,
                          "effective_GB_s": nominal_bytes / (transformed - allocated),
                          "bandwidth_note": "Nominal element traffic; includes Python integer/index overhead, not a DRAM hardware counter",
                          "state_sha256": state_sha}}


def reduce_memory(outputs):
    return {"total_elements": sum(row["count"] for row in outputs),
            "worker_state_sha256": [row["state_sha256"] for row in outputs]}


def run_trial(base, p):
    return executor_trial(memory_kernel, [{"count": base, "passes": PASSES}] * p,
                          reduce_memory, p)


def workload(base, p=1):
    return {"base": base, "elements_per_worker": base, "total_elements": p * base,
            "private_bytes_per_worker": base * 8, "total_buffer_bytes": p * base * 8,
            "passes": PASSES, "work_ratio": float(p)}


def main(argv=None):
    args = arguments(2, argv)
    # Size limits protect RAM; they never silently reduce the 40-pass workload.
    available = memory_available()
    maximum = int(available * 0.55 / (max(COUNTS) * 8)) if available else None
    minimum = max(1 << 20, math.ceil(4 * cache_bytes(2) / 8),
                  math.ceil(2 * cache_bytes(3) / 8))
    if args.fast:
        minimum = max(65536, math.ceil(1.25 * cache_bytes(2) / 8))
    config = calibrated_config(args, 2, {"base": 2048}, pilot_n=131072,
        target_s=150, lower_s=135, upper_s=165,
        trial_function=lambda n: run_trial(n, 1), workload_function=workload,
        minimum=minimum, maximum=maximum,
        extra={"passes": PASSES, "available_memory_at_calibration": available,
               "maximum_base_for_8_workers": maximum, "minimum_base_for_caches": minimum})
    base = config["base"]
    if not args.smoke and available is not None and base * max(COUNTS) * 8 > available * 0.75:
        raise RuntimeError("Available memory fell below the calibrated safety margin; close other applications")
    done = completed_trials(args, 2)
    for p in COUNTS:
        for repeat in (1, 2):
            if ("default", p, repeat) in done:
                continue
            log_trial(args, 2, "default", p, repeat, workload(base, p), run_trial(base, p))


if __name__ == "__main__":
    mp.freeze_support()
    main()
