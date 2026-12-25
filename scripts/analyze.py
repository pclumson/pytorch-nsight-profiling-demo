"""Summarise a SQLite export of an Nsight Systems report (standard library only).

    nsys export --type sqlite -o run.sqlite run.nsys-rep
    python scripts/analyze.py run.sqlite
"""

import sqlite3
import sys
from pathlib import Path


def busy_time(intervals, lo, hi):
    """Total time in [lo, hi] covered by at least one interval."""
    total, end = 0, lo
    for a, b in sorted(intervals):
        a, b = max(a, end), min(b, hi)
        if b > a:
            total += b - a
            end = b
    return total


def analyze(path):
    if not Path(path).is_file():
        raise ValueError(f"{path}: no such file")
    db = sqlite3.connect(path)
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master")}

    def query(table, sql, *params):
        # nsys omits a table entirely when it recorded no such events
        return db.execute(sql, params).fetchall() if table in tables else []

    # NVTX text is stored inline or as a reference into StringIds
    ranges = query(
        "NVTX_EVENTS",
        "SELECT COALESCE(e.text, s.value), e.start, e.end FROM NVTX_EVENTS e "
        "LEFT JOIN StringIds s ON e.textId = s.id WHERE e.end IS NOT NULL",
    )
    window = next(((a, b) for name, a, b in ranges if name == "measured"), None)
    if window is None:
        raise ValueError(f"{path}: no 'measured' NVTX range; was workload.py profiled?")
    lo, hi = window

    kernels = query(
        "CUPTI_ACTIVITY_KIND_KERNEL",
        "SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k "
        "JOIN StringIds s ON k.shortName = s.id WHERE k.end > ? AND k.start < ?", lo, hi,
    )
    if not kernels:
        raise ValueError(f"{path}: no CUDA kernels recorded; this nsys version may not support the GPU")
    copies = query(
        "CUPTI_ACTIVITY_KIND_MEMCPY",
        "SELECT start, end, bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > ? AND start < ?", lo, hi,
    )
    db.close()

    phases, by_kernel = {}, {}
    for name, a, b in ranges:
        if a >= lo and b <= hi and name != "measured" and not name.startswith("step_"):
            phases[name] = phases.get(name, 0) + b - a
    for name, a, b in kernels:
        total, count = by_kernel.get(name, (0, 0))
        by_kernel[name] = (total + b - a, count + 1)

    wall = hi - lo
    kernel_busy = busy_time([(a, b) for _, a, b in kernels], lo, hi)
    return {
        "wall_ms": wall / 1e6,
        "steps": sum(name.startswith("step_") for name, _, _ in ranges),
        "gpu_busy_pct": 100 * kernel_busy / wall,
        "memcpy_pct": 100 * busy_time([(a, b) for a, b, _ in copies], lo, hi) / wall,
        "memcpy_mib": sum(n for _, _, n in copies) / 2**20,
        "phases_ms": {k: v / 1e6 for k, v in sorted(phases.items(), key=lambda kv: -kv[1])},
        "kernels": sorted(((n, t / 1e6, c) for n, (t, c) in by_kernel.items()), key=lambda x: -x[1]),
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: analyze.py REPORT.sqlite")
    try:
        r = analyze(sys.argv[1])
    except (ValueError, sqlite3.Error) as e:
        raise SystemExit(f"error: {e}")
    print(f"Profiled window : {r['wall_ms']:.1f} ms over {r['steps']} steps")
    print(f"GPU kernels busy: {r['gpu_busy_pct']:.1f}%  (idle {100 - r['gpu_busy_pct']:.1f}%)")
    print(f"Memory copies   : {r['memcpy_pct']:.2f}% of window, {r['memcpy_mib']:.1f} MiB")
    print("\nCPU time per phase (CUDA is asynchronous: this is launch/wait time, not GPU time)")
    for name, ms in r["phases_ms"].items():
        print(f"  {name:<12}{ms:>10.1f} ms {100 * ms / r['wall_ms']:>6.1f}%")
    print("\nTop 10 GPU kernels")
    kernel_total = sum(ms for _, ms, _ in r["kernels"])
    for name, ms, count in r["kernels"][:10]:
        print(f"  {ms:>9.1f} ms {100 * ms / kernel_total:>5.1f}% {count:>6}x  {name[:70]}")


if __name__ == "__main__":
    main()
