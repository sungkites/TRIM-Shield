"""Single entry point for the supplied analyses. Python 3.10+ standard library."""
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "SHA256SUMS.txt").open(encoding="utf-8") as f:
        for record in f:
            digest, name = record.rstrip().split("  ", 1)
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise ValueError("File differs from the distribution: " + name)
    out = ROOT / "reproduced"
    steps = (["primary/verify_outcomes.py", "--out", str(out)],
             ["verify_tradeoffs.py"], ["verify_auxiliary.py"], ["expression/run_all.py"], ["classifier/run_all.py"])
    for step in steps:
        subprocess.run([sys.executable, "-B", *step], cwd=ROOT, check=True)
    for expected in (ROOT / "expected").glob("*.csv"):
        if expected.read_bytes() != (out / expected.name).read_bytes():
            raise ValueError("Mismatch in " + expected.name)
    print("All supplied checks passed.")


if __name__ == "__main__":
    main()
