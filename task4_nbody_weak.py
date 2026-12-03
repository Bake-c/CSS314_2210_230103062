"""Task 4: exactly the same all-pairs solver via Pool.map and shared memory."""
from array import array
import hashlib
import math
import multiprocessing as mp
from multiprocessing import shared_memory
import random
import time

import common
from common import (COUNTS, _initialize_worker, _worker_call, arguments,
                    calibrated_config, completed_trials, digest, executor_trial,
                    log_trial, measurement, read_jsonl, snapshot, worker_seed)

TIMESTEPS = 25
DT = 0.001
SOFTENING_SQUARED = 0.0001


def initial_state(count):
    rng = random.Random(worker_seed(0))
    positions = array("d", (rng.uniform(-1.0, 1.0) for _ in range(3 * count)))
    velocities = array("d", (rng.uniform(-0.001, 0.001) for _ in range(3 * count)))
    return positions, velocities


def particle_range(count, p, worker_id):
    return count * worker_id // p, count * (worker_id + 1) // p


def forces(positions, count, begin, end):
    acceleration = array("d")
    mass = 1.0 / count
    for i in range(begin, end):
        offset = 3 * i
        xi, yi, zi = positions[offset], positions[offset + 1], positions[offset + 2]
        ax = ay = az = 0.0
        for j in range(count):
            if j == i:
                continue
            other = 3 * j
            dx, dy, dz = positions[other] - xi, positions[other + 1] - yi, positions[other + 2] - zi
            radius_squared = dx * dx + dy * dy + dz * dz + SOFTENING_SQUARED
            inverse = 1.0 / math.sqrt(radius_squared)
            factor = mass * inverse * inverse * inverse
            ax += dx * factor
            ay += dy * factor
            az += dz * factor
        acceleration.extend((ax, ay, az))
    return acceleration


def integrate(positions, velocities, acceleration, begin, end, acceleration_offset=0):
    for index in range(3 * begin, 3 * end):
        velocities[index] += DT * acceleration[index - acceleration_offset]
        positions[index] += DT * velocities[index]


def state_result(positions, velocities, count, steps):
    state = hashlib.sha256()
    state.update(memoryview(positions).cast("B"))
    state.update(memoryview(velocities).cast("B"))
    return {"particles": count, "timesteps": steps, "state_sha256": state.hexdigest(),
            "position_sum": math.fsum(positions), "velocity_sum": math.fsum(velocities)}


def ipc_force_kernel(payload, worker_id):
    count, begin, end = payload["count"], payload["begin"], payload["end"]
    acceleration = forces(payload["positions"], count, begin, end)
    return {"begin": begin, "end": end, "acceleration": acceleration,
            "telemetry": {"begin": begin, "end": end, "step": payload["step"],
                          "full_state_coordinate_bytes": 3 * count * 8}}


def _pool_force_job(job):
    return _worker_call(ipc_force_kernel, job, job["worker_id"])


def ipc_trial(base, p, steps=TIMESTEPS):
    count = round(math.sqrt(p) * base)
    parent_before = snapshot()
    unix_start, start = time.time_ns(), time.perf_counter_ns()
    ctx = mp.get_context("spawn")
    ready, gate, startup = ctx.Barrier(p + 1), ctx.Event(), ctx.Queue()
    pool = None
    workers = []
    parallel_ns = 0
    integration_ns = 0
    try:
        positions, velocities = initial_state(count)
        pool = ctx.Pool(p, initializer=_initialize_worker,
                        initargs=(ready, gate, startup, {}))
        ready.wait(timeout=180)
        initialized = [startup.get(timeout=30) for _ in range(p)]
        setup_end = time.perf_counter_ns()
        gate.set()
        for step in range(steps):
            jobs = []
            for worker_id in range(p):
                begin, end = particle_range(count, p, worker_id)
                jobs.append({"count": count, "begin": begin, "end": end,
                             "positions": positions, "step": step, "worker_id": worker_id})
            parallel_start = time.perf_counter_ns()
            # Full positions are pickled for each partition, at EVERY timestep.
            results = pool.map(_pool_force_job, jobs, chunksize=1)
            parallel_ns += time.perf_counter_ns() - parallel_start
            integration_start = time.perf_counter_ns()
            for result in results:
                output = result.pop("output")
                integrate(positions, velocities, output["acceleration"],
                          output["begin"], output["end"], 3 * output["begin"])
                result["result_summary"] = output["telemetry"]
                workers.append(result)
            integration_ns += time.perf_counter_ns() - integration_start
        output = state_result(positions, velocities, count, steps)
        output_sha = digest(output)
        reduce_end = time.perf_counter_ns()
    finally:
        gate.set()
        if pool is not None:
            # On exceptions, do not leave waiting Pool workers alive.
            import sys
            if sys.exc_info()[0] is not None:
                pool.terminate()
            else:
                pool.close()
            pool.join()
        startup.close()
        startup.join_thread()
    finish = time.perf_counter_ns()
    setup_ns = setup_end - start
    reduce_ns = reduce_end - setup_end - parallel_ns
    result = measurement(start, setup_ns, parallel_ns, reduce_ns, finish,
        unix_start, parent_before, initialized, workers, output, output_sha)
    result["serial_integration_ns"] = integration_ns
    result["state_exchange"] = "Pool.map: full position array pickled for each worker each timestep"
    return result


def shared_kernel(payload, worker_id):
    context = common.WORKER_CONTEXT
    count, p, steps = payload["count"], payload["p"], payload["steps"]
    block = shared_memory.SharedMemory(name=context["name"])
    view = block.buf.cast("d")
    positions, velocities, acceleration = view[:3 * count], view[3 * count:6 * count], view[6 * count:]
    begin, end = particle_range(count, p, worker_id)
    force_ns = wait_ns = integration_ns = 0
    try:
        for _ in range(steps):
            started = time.perf_counter_ns()
            local = forces(positions, count, begin, end)
            acceleration[3 * begin:3 * end] = memoryview(local)
            force_end = time.perf_counter_ns()
            context["barrier"].wait(timeout=600)
            integration_start = time.perf_counter_ns()
            integrate(positions, velocities, acceleration, begin, end)
            integration_end = time.perf_counter_ns()
            context["barrier"].wait(timeout=600)
            stopped = time.perf_counter_ns()
            force_ns += force_end - started
            integration_ns += integration_end - integration_start
            wait_ns += integration_start - force_end + stopped - integration_end
        return {"telemetry": {"begin": begin, "end": end, "steps": steps,
                              "force_ns": force_ns, "barrier_wait_ns": wait_ns,
                              "integration_ns": integration_ns}}
    except BaseException:
        context["barrier"].abort()
        raise
    finally:
        positions.release()
        velocities.release()
        acceleration.release()
        view.release()
        block.close()


def shared_trial(base, p, steps=TIMESTEPS):
    count = round(math.sqrt(p) * base)

    def prepare(ctx):
        positions, velocities = initial_state(count)
        block = shared_memory.SharedMemory(create=True, size=9 * count * 8)
        view = block.buf.cast("d")
        try:
            view[:3 * count] = memoryview(positions)
            view[3 * count:6 * count] = memoryview(velocities)
        except BaseException:
            view.release()
            block.close()
            block.unlink()
            raise

        def reduce_state(_outputs):
            pos, vel = view[:3 * count], view[3 * count:6 * count]
            try:
                return state_result(pos, vel, count, steps)
            finally:
                pos.release()
                vel.release()

        def cleanup():
            view.release()
            block.close()
            block.unlink()

        payloads = [{"count": count, "p": p, "steps": steps}] * p
        return payloads, reduce_state, {"name": block.name, "barrier": ctx.Barrier(p)}, cleanup

    result = executor_trial(shared_kernel, [], None, p, prepare=prepare)
    result["state_exchange"] = "SharedMemory: shared positions/velocities/accelerations, Barrier(p) twice per timestep"
    return result


def workload(base, p=1, steps=TIMESTEPS):
    count = round(math.sqrt(p) * base)
    return {"base": base, "N1": base, "particles": count, "timesteps": steps,
            "pair_interactions": steps * count * (count - 1),
            "work_ratio": count * (count - 1) / (base * (base - 1)),
            "N_squared_ratio": count * count / (base * base),
            "nominal_work_ratio": float(p)}


def main(argv=None):
    args = arguments(4, argv)
    config = calibrated_config(args, 4, {"base": 24, "steps": 3}, pilot_n=64,
        target_s=160, lower_s=144, upper_s=176, exponent=2, minimum=2,
        trial_function=lambda n: ipc_trial(n, 1), workload_function=workload,
        extra={"steps": TIMESTEPS})
    base, steps = config["base"], config["steps"]
    done = completed_trials(args, 4)
    # Interleave variants at each p to reduce drift and compare immediately.
    for p in COUNTS:
        rows = {}
        for mode, runner in (("ipc", ipc_trial), ("shared", shared_trial)):
            key = (mode, p, 1)
            if key in done:
                rows[mode] = done[key]
            else:
                result = runner(base, p, steps)
                rows[mode] = log_trial(args, 4, mode, p, 1, workload(base, p, steps), result)
        if rows["ipc"]["output_sha256"] != rows["shared"]["output_sha256"]:
            raise RuntimeError(f"N-body result mismatch at p={p}; preserve logs for diagnosis")
        print(f"Task 4 p={p}: IPC and SharedMemory SHA-256 MATCH", flush=True)
    if args.ensure_runtime and not args.smoke:
        # Faster-than-calibration trials can otherwise leave the mandatory grid
        # below 95 minutes. Add real, paired full-size work; never idle or edit time.
        total_ns = sum(row["wall_ns"] for task in range(1, 5)
                       for row in read_jsonl(args.logs / f"task{task}.jsonl"))
        done = completed_trials(args, 4)
        repeat = 2
        while True:
            keys = [(mode, 1, repeat) for mode in ("ipc", "shared")]
            present = [key in done for key in keys]
            if all(present):
                repeat += 1
                continue
            if total_ns >= 5_700_000_000_000 and not any(present):
                break
            print(f"Recorded trial time {total_ns / 1e9:.1f}s; completing additional full N-body pair {repeat}", flush=True)
            rows = []
            for mode, runner in (("ipc", ipc_trial), ("shared", shared_trial)):
                key = (mode, 1, repeat)
                if key not in done:
                    result = runner(base, 1, steps)
                    done[key] = log_trial(args, 4, mode, 1, repeat,
                                          workload(base, 1, steps), result)
                    total_ns += result["wall_ns"]
                rows.append(done[key])
            if rows[0]["output_sha256"] != rows[1]["output_sha256"]:
                raise RuntimeError("Additional N-body IPC/shared hash mismatch")
            repeat += 1


if __name__ == "__main__":
    mp.freeze_support()
    main()
