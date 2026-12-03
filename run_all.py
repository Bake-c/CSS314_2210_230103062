"""Run/resume tasks sequentially, commit genuine full logs, capture verifier stdout."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from common import ROOT, arguments
from verify_gustafson import validate_task

SCRIPTS = ("task1_mc.py", "task2_membw.py", "task3_serial_dom.py", "task4_nbody_weak.py")


@contextmanager
def run_lock():
    # The OS releases the lock even after a crash. The file itself may remain.
    handle = (ROOT / ".run.lock").open("a+b")
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError("Another run is already using this project") from exc
    try:
        yield
    finally:
        handle.close()


def git(*args, capture=True):
    result = subprocess.run(["git", "-c", f"safe.directory={ROOT.as_posix()}", *args], cwd=ROOT, check=False,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None, text=True, encoding="utf-8",
        errors="replace")
    if result.returncode:
        detail = (result.stderr or result.stdout or "See Git output above").strip()
        raise RuntimeError(f"Git {' '.join(args)} failed (exit {result.returncode}): {detail}")
    return result.stdout


def has_staged_changes():
    # Porcelain works before the first commit and does not need diff --cached.
    status = git("status", "--porcelain=v1", "--untracked-files=no", "--no-renames", "-z")
    return any(record and record[0] not in " ?!" for record in status.split("\0"))


def commit_files(paths, message):
    relative = [path.relative_to(ROOT).as_posix() for path in paths]
    git("add", "--", *relative)
    if has_staged_changes():
        git("commit", "--no-gpg-sign", "-m", message, capture=False)


def prepare_git():
    if shutil.which("git") is None:
        raise RuntimeError("Install Git before the FULL run")
    if any(os.environ.get(key) for key in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE")):
        raise RuntimeError("Remove Git date overrides; commits must use genuine current timestamps")
    if not (ROOT / ".git").exists():
        git("init", "--initial-branch=main", capture=False)
    git("var", "GIT_AUTHOR_IDENT")  # Fail before spending hours if identity is missing.
    if has_staged_changes():
        raise RuntimeError("Commit or unstage existing staged changes before running the experiment")
    tracked = list(ROOT.glob("*.py")) + list(ROOT.glob("*.txt")) + [ROOT / ".gitignore", ROOT / ".gitattributes"]
    tracked += list(ROOT.glob("*.sh")) + list(ROOT.glob("*.ps1")) + list(ROOT.glob("*.cmd"))
    commit_files(tracked, "Implement calibrated Gustafson weak-scaling experiments")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Small Windows/Linux correctness run; no Git commits")
    parser.add_argument("--fast", action="store_true", help="All trials, short calibration and no 95-minute minimum")
    parser.add_argument("--logs", type=Path)
    options = parser.parse_args(argv)
    if options.smoke and options.fast:
        parser.error("Choose --smoke or --fast")
    logs = (options.logs or ROOT / ("smoke/logs" if options.smoke else "fast_logs" if options.fast else "logs")).resolve()
    if not options.smoke:
        logs.relative_to(ROOT)  # Raw logs must be inside the repository for commits.
    with run_lock():
        if not options.smoke:
            prepare_git()
        forwarded = ["--logs", str(logs)] + (["--smoke"] if options.smoke else ["--fast"] if options.fast else [])
        setup = arguments(1, forwarded)
        if not options.smoke:
            commit_files([logs / "manifest.json"], "Bind run to machine, interpreter and measured source hashes")
        for task, script in enumerate(SCRIPTS, 1):
            print(f"\n=== TASK {task}/4 ({setup.profile}) ===", flush=True)
            task_flags = ["--ensure-runtime"] if task == 4 and not options.smoke and not options.fast else []
            subprocess.run([sys.executable, "-S", "-u", str(ROOT / script), *forwarded, *task_flags],
                           cwd=ROOT, check=True)
            validate_task(logs, task, setup.manifest, strict=not options.smoke)
            if not options.smoke:
                commit_files(sorted(logs.glob(f"task{task}.*")),
                             f"Record Task {task} raw telemetry immediately after completion")
        print("\n=== FINAL VERIFICATION ===", flush=True)
        result = subprocess.run([sys.executable, "-S", str(ROOT / "verify_gustafson.py"), *forwarded],
                                cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        output_path = ROOT / ("smoke/RESULTS.txt" if options.smoke else "RESULTS.txt")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(result.stdout)  # Exact captured verifier stdout.
        sys.stdout.buffer.write(result.stdout)
        sys.stdout.buffer.flush()
        if result.stderr:
            sys.stderr.buffer.write(result.stderr)
        if result.returncode:
            raise RuntimeError(f"Verification failed; inspect {output_path}. Raw logs are preserved.")
        if not options.smoke:
            commit_files([output_path], "Capture complete terminal verification in RESULTS.txt")
        print(f"\nDONE: {output_path}", flush=True)
        if not options.smoke:
            print("Repository is ready. Add your remote and push the genuine history; see README_RU.txt.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Completed trials are saved; rerun the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
