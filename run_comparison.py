"""Design the speckle sorter with WFM and with GA, evaluate both, and compare to the paper.

Runs each selected algorithm on the same task, evaluates the final masks on a padded
grid, saves masks and traces to --out, and prints a table next to the published
crosstalk (d=55, M=5: about 18% for WFM and 2% for GA).

Example:
    python run_comparison.py --modes 55 --planes 5 --iterations 300
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mplc.algorithms import GAConfig, WFMConfig, run_ga, run_wfm
from mplc.optics import MPLC, SystemConfig
from mplc.sorter import DATA_PATH, SorterMetrics, evaluate_padded, load_speckle_sorter

PAPER_CROSSTALK = {"WFM": 0.18, "GA": 0.02}  # only valid for d=55, M=5


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DATA_PATH, help="downloaded automatically if missing")
    p.add_argument("--out", type=Path, default=Path("outputs/stage_a"))
    p.add_argument("--modes", type=int, default=55)
    p.add_argument("--planes", type=int, default=5)
    p.add_argument("--n-px", type=int, default=700)
    p.add_argument("--iterations", type=int, default=300)
    p.add_argument("--algorithms", nargs="+", choices=["WFM", "GA"], default=["WFM", "GA"])
    p.add_argument("--single", action="store_true", help="complex64 instead of complex128 (halves memory)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def report(results: dict[str, SorterMetrics], n_modes: int, n_planes: int) -> None:
    print(f"\nFinal (padded evaluation), d={n_modes}, M={n_planes}")
    print(f"{'method':<6} {'crosstalk':>10} {'efficiency':>11} {'loc.fid':>8} {'paper C_r':>10}")
    for name, m in results.items():
        anchor = PAPER_CROSSTALK.get(name) if (n_modes, n_planes) == (55, 5) else None
        anchor_txt = f"{100 * anchor:9.1f}%" if anchor is not None else f"{'-':>10}"
        print(f"{name:<6} {100 * m.crosstalk:9.2f}% {100 * m.efficiency:10.2f}% {100 * m.loc_fidelity:7.2f}% {anchor_txt}")


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dtype = torch.complex64 if args.single else torch.complex128

    system = SystemConfig(n_px=args.n_px, n_planes=args.planes)
    mplc = MPLC(system, device, dtype)
    task = load_speckle_sorter(args.data, args.modes, args.n_px, device, dtype)
    args.out.mkdir(parents=True, exist_ok=True)

    runners = {
        "WFM": lambda: run_wfm(mplc, task, WFMConfig(iterations=args.iterations)),
        "GA": lambda: run_ga(mplc, task, GAConfig(iterations=args.iterations)),
    }

    results: dict[str, SorterMetrics] = {}
    for name in args.algorithms:
        print(f"\n=== {name} ===")
        masks, history = runners[name]()
        results[name] = evaluate_padded(mplc, masks, task)
        torch.save(
            {
                "masks": masks.cpu(),
                "history": history.as_dict(),
                "final": results[name],
                "system": system,
                "n_modes": args.modes,
            },
            args.out / f"{name.lower()}_d{args.modes}_M{args.planes}.pt",
        )

    report(results, args.modes, args.planes)


if __name__ == "__main__":
    main()
