"""Profile the workload across one setting and print a Markdown table."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

from analyze import analyze

ROOT = Path(__file__).resolve().parent.parent
SWEEPS = {
    "batch": [(str(n), ["--batch-size", str(n)]) for n in (16, 32, 64, 128)],
    "workers": [(str(n), ["--workers", str(n)]) for n in (0, 2, 4, 8)],
    "pin": [("False", ["--no-pin-memory"]), ("True", ["--pin-memory"])],
}


def profile(nsys, name, flags):
    out = ROOT / "profiles" / name
    result = subprocess.run(
        [nsys, "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
         "--capture-range=cudaProfilerApi", "--capture-range-end=stop",
         "--force-overwrite=true", "-o", str(out),
         sys.executable, str(ROOT / "workload.py"), *flags],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    if "OutOfMemoryError" in result.stdout:
        return None
    speed = re.search(r"([\d.]+) images/s", result.stdout)
    if result.returncode or not speed:
        raise SystemExit(f"{name} failed:\n{result.stdout}")
    subprocess.run(
        [nsys, "export", "--quiet=true", "--type", "sqlite", "--force-overwrite=true",
         "-o", f"{out}.sqlite", f"{out}.nsys-rep"],
        check=True,
    )
    return float(speed[1]), analyze(f"{out}.sqlite")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sweep", choices=SWEEPS)
    p.add_argument("extra", nargs="*", help="extra workload.py flags, after --")
    args = p.parse_args()
    (ROOT / "profiles").mkdir(exist_ok=True)

    print(f"| {args.sweep} | images/s | GPU busy | GPU idle | Memcpy | CPU waiting for data |")
    print("|---|---|---|---|---|---|", flush=True)
    for label, flags in SWEEPS[args.sweep]:
        result = profile(os.environ.get("NSYS", "nsys"), f"sweep_{args.sweep}_{label}", args.extra + flags)
        if result is None:
            print(f"| {label} | out of GPU memory | | | | |", flush=True)
            continue
        speed, r = result
        wait = 100 * r["phases_ms"].get("data_wait", 0) / r["wall_ms"]
        print(f"| {label} | {speed:.1f} | {r['gpu_busy_pct']:.1f}% | {100 - r['gpu_busy_pct']:.1f}% "
              f"| {r['memcpy_pct']:.2f}% | {wait:.1f}% |", flush=True)


if __name__ == "__main__":
    main()
