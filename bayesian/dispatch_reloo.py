import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def arguments(family, variant, data_dir, results):
    name = f"{family}-{variant}"
    summary = json.loads((results / f"{name}.json").read_text())
    with np.load(results / f"{name}.npz") as archive:
        k = archive["k"]
    for index in np.flatnonzero(k > summary["good_k"]):
        outfile = results / "reloo" / f"{name}-{index}.json"
        if not outfile.is_file():
            yield [
                sys.executable,
                "-m",
                "bayesian.reloo",
                str(data_dir / f"{family}-design.npz"),
                family,
                variant,
                str(index),
                str(outfile),
            ]


def run(command):
    subprocess.run(command, check=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("results", type=Path)
    cli.add_argument("variants", nargs="+")
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    (args.results / "reloo").mkdir(exist_ok=True)
    commands = [
        command
        for tag in args.variants
        for command in arguments(*tag.split("-", 1), args.data, args.results)
    ]
    print("refits", len(commands), flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for _ in executor.map(run, commands):
            pass
