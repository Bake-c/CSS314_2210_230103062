"""Task 1: reproducible, randomly shifted Halton Brownian path integration."""
import math
import multiprocessing as mp
import random

from common import (COUNTS, arguments, calibrated_config, completed_trials,
                    digest, executor_trial, log_trial, worker_seed)

PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37,
          41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89)
PATH_STEPS = 12


def radical_inverse(index, base):
    value, factor = 0.0, 1.0 / base
    while index:
        index, digit = divmod(index, base)
        value += digit * factor
        factor /= base
    return value


def mc_kernel(payload, worker_id):
    count, steps = payload["count"], payload["steps"]
    seed = worker_seed(worker_id)
    rng = random.Random(seed)
    shifts = [rng.random() for _ in range(2 * steps)]
    dt, root_dt = 1.0 / steps, math.sqrt(1.0 / steps)
    totals, squares, batch, batch_sq = [], [], [], []
    # Integrate E[exp(-integral_0^1 X(t)^2 dt)] for X(0)=0.5.
    # Each path uses 2*steps distinct Halton dimensions, shifted per worker.
    for index in range(1, count + 1):
        x, area_terms = 0.5, []
        for step in range(steps):
            dim = 2 * step
            u = max((radical_inverse(index, PRIMES[dim]) + shifts[dim]) % 1.0, 1e-15)
            v = (radical_inverse(index, PRIMES[dim + 1]) + shifts[dim + 1]) % 1.0
            normal = math.sqrt(-2.0 * math.log(u)) * math.cos(math.tau * v)
            x += normal * root_dt
            area_terms.append(x * x)
        payoff = math.exp(-dt * math.fsum(area_terms))
        batch.append(payoff)
        batch_sq.append(payoff * payoff)
        if len(batch) == 4096:
            totals.append(math.fsum(batch))
            squares.append(math.fsum(batch_sq))
            batch.clear()
            batch_sq.clear()
    totals.append(math.fsum(batch))
    squares.append(math.fsum(batch_sq))
    total, square = math.fsum(totals), math.fsum(squares)
    return {"count": count, "sum": total, "sum_sq": square,
            "telemetry": {"count": count, "path_steps": steps,
                          "seed_sha256": f"{seed:064x}",
                          "state_sha256": digest([count, total, square])}}


def reduce_mc(outputs):
    count = sum(row["count"] for row in outputs)
    total = math.fsum(row["sum"] for row in outputs)
    square = math.fsum(row["sum_sq"] for row in outputs)
    mean = total / count
    return {"count": count, "sum": total, "sum_sq": square, "integral_estimate": mean,
            "payoff_variance": max(0.0, square / count - mean * mean)}


def run_trial(base, p, steps=PATH_STEPS):
    return executor_trial(mc_kernel, [{"count": base, "steps": steps}] * p, reduce_mc, p)


def workload(base, p=1, steps=PATH_STEPS):
    return {"base": base, "total_samples": p * base, "samples_per_worker": base,
            "path_steps": steps, "work_ratio": float(p)}


def main(argv=None):
    args = arguments(1, argv)
    config = calibrated_config(args, 1, {"base": 64, "steps": 4},
        pilot_n=4096, target_s=195, lower_s=180, upper_s=210,
        trial_function=lambda n: run_trial(n, 1), workload_function=workload,
        extra={"steps": PATH_STEPS})
    base, steps = config["base"], config["steps"]
    done = completed_trials(args, 1)
    for p in COUNTS:
        for repeat in range(1, 4):
            if ("default", p, repeat) in done:
                continue
            result = run_trial(base, p, steps)
            log_trial(args, 1, "default", p, repeat, workload(base, p, steps), result)


if __name__ == "__main__":
    mp.freeze_support()
    main()
