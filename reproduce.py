"""Run the model without writing to the source or reference directories."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent


def compare_outputs(folder, strict):
    checks = (BASE / "reference" / "output_hashes.sha256").read_text().splitlines()
    changed = []
    for line in checks:
        digest, name = line.split("  ")
        path = folder / "results" / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(name)
    print(f"{len(checks)-len(changed)}/{len(checks)} data files match the reference bytes.")
    if changed:
        print("Inspect platform or numerical differences in", ", ".join(changed))
        if strict:
            raise SystemExit("Exact file comparison failed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for results and figures")
    parser.add_argument("--workers", type=int, default=4, help="Processes for fitting and timing")
    parser.add_argument("--strict", action="store_true", help="Require identical reference data bytes")
    args = parser.parse_args()
    dest = args.output.resolve()
    if args.workers < 1 or dest.exists():
        parser.error("Use a positive worker count and a new output directory.")
    if (BASE / "model") in dest.parents or (BASE / "reference") in dest.parents:
        parser.error("Choose a directory outside model/ and reference/.")
    dest.mkdir(parents=True)
    env = os.environ.copy()
    env.update(WP1_WORKERS=str(args.workers), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    env.pop("PYTHONOPTIMIZE", None)
    with TemporaryDirectory() as tmp:
        work = Path(tmp) / "model"
        shutil.copytree(BASE / "model", work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        subprocess.run([sys.executable, "-B", "-u", str(work / "simulate.py"), str(dest),
                        str(BASE / "reference")], cwd=work, check=True, env=env)
    compare_outputs(dest, args.strict)
    print("Results are in", dest)


if __name__ == "__main__":
    main()
