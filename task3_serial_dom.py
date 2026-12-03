"""Task 3: parallel cryptographic features, then a centralized sort/reduction."""
import hashlib
import multiprocessing as mp
import struct

from common import (COUNTS, MASK64, arguments, calibrated_config, completed_trials,
                    executor_trial, log_trial, memory_available, worker_seed)

HASH_ROUNDS = 1024
CORRELATION_WINDOW = 8


def feature_kernel(payload, worker_id):
    seed = worker_seed(worker_id).to_bytes(32, "big")
    candidates = []
    for index in range(payload["count"]):
        state = hashlib.sha256(seed + index.to_bytes(8, "big")).digest()
        for _ in range(payload["rounds"] - 1):
            state = hashlib.sha256(state).digest()
        # A short fingerprint creates genuine collision groups for the reducer.
        # The second component retains 64 digest bits; exact duplicates are deduped.
        if state[0] & 1 == 0:
            candidates.append((int.from_bytes(state[:4], "big") & ((1 << 20) - 1),
                               int.from_bytes(state[8:16], "big")))
    return {"candidates": candidates, "generated": payload["count"],
            "telemetry": {"generated": payload["count"], "retained": len(candidates),
                          "sha256_rounds_per_record": payload["rounds"]}}


def merge_sort(items):
    """Deterministic bottom-up merge sort, with an explicit serial merge phase."""
    source = list(items)
    size = len(source)
    target = [None] * size
    width = 1
    while width < size:
        for start in range(0, size, 2 * width):
            middle, stop = min(start + width, size), min(start + 2 * width, size)
            left, right, dest = start, middle, start
            while left < middle and right < stop:
                if source[left] <= source[right]:
                    target[dest], left = source[left], left + 1
                else:
                    target[dest], right = source[right], right + 1
                dest += 1
            while left < middle:
                target[dest], left, dest = source[left], left + 1, dest + 1
            while right < stop:
                target[dest], right, dest = source[right], right + 1, dest + 1
        source, target = target, source
        width *= 2
    return source


def reduce_features(outputs):
    merged = merge_sort([item for output in outputs for item in output["candidates"]])
    state = hashlib.sha256()
    previous, last_key, group_count = None, None, 0
    unique, collision_pairs, correlation, recent = 0, 0, 0, []
    for item in merged:
        if item == previous:
            continue
        previous = item
        key, value = item
        unique += 1
        state.update(struct.pack("!QQ", key, value))
        if key == last_key:
            collision_pairs += group_count
            group_count += 1
        else:
            last_key, group_count = key, 1
        # Explicit deterministic cross-correlation with a fixed preceding window.
        for old_key, old_value in recent:
            correlation = (correlation + (key ^ old_key) * (value ^ old_value)) & MASK64
        recent.append(item)
        if len(recent) > CORRELATION_WINDOW:
            recent.pop(0)
    return {"generated": sum(output["generated"] for output in outputs),
            "retained_before_dedup": len(merged), "unique_candidates": unique,
            "collision_pairs": collision_pairs, "cross_correlation_u64": correlation,
            "merged_state_sha256": state.hexdigest()}


def run_trial(base, p, rounds=HASH_ROUNDS):
    return executor_trial(feature_kernel, [{"count": base, "rounds": rounds}] * p,
                          reduce_features, p)


def workload(base, p=1, rounds=HASH_ROUNDS):
    return {"base": base, "records_per_worker": base, "total_records": p * base,
            "hash_rounds": rounds, "correlation_window": CORRELATION_WINDOW,
            "work_ratio": float(p)}


def main(argv=None):
    args = arguments(3, argv)
    available = memory_available()
    # Conservative allowance for tuples/integers, IPC copies and serial sort lists.
    maximum = int(available * 0.45 / (max(COUNTS) * 256)) if available else None
    config = calibrated_config(args, 3, {"base": 128, "rounds": 8},
        pilot_n=512, target_s=150, lower_s=135, upper_s=165,
        trial_function=lambda n: run_trial(n, 1), workload_function=workload,
        maximum=maximum, extra={"rounds": HASH_ROUNDS,
                               "maximum_base_for_memory": maximum})
    base, rounds = config["base"], config["rounds"]
    done = completed_trials(args, 3)
    for p in COUNTS:
        for repeat in (1, 2):
            if ("default", p, repeat) in done:
                continue
            log_trial(args, 3, "default", p, repeat, workload(base, p, rounds),
                      run_trial(base, p, rounds))


if __name__ == "__main__":
    mp.freeze_support()
    main()
