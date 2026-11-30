"""Run many training jobs in parallel.

Each non-empty line of the job file is an argument string for scripts.train_dqn.
Run from the project root:  python -m scripts.run_batch jobs.txt --workers 20 --prefix b1
"""
import argparse
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("jobs")
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--prefix", default="batch")
    p.add_argument("--module", default="scripts.train_dqn", help="module the argument strings are for")
    args = p.parse_args()

    lines = [ln.strip() for ln in Path(args.jobs).read_text().splitlines() if ln.strip()]
    logs = Path("results/logs")
    logs.mkdir(parents=True, exist_ok=True)

    def run(item):
        i, line = item
        with open(logs / f"{args.prefix}_{i:03d}.log", "w") as f:
            f.write(line + "\n")
            f.flush()
            return subprocess.call([sys.executable, "-u", "-m", args.module, *shlex.split(line)],
                                   stdout=f, stderr=subprocess.STDOUT)

    with ThreadPoolExecutor(args.workers) as pool:
        codes = list(pool.map(run, enumerate(lines)))
    failed = [i for i, c in enumerate(codes) if c != 0]
    print(f"{len(lines)} jobs, {len(failed)} failed", failed if failed else "")


if __name__ == "__main__":
    main()
