import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wallsweep.conditions import GUST_LEVELS, VAL_SET
from wallsweep.controller import BOUNDS, HAND_TUNED, Params

METHODS = {"nsga": ("NSGA-II", "tab:blue"), "random": ("Random search", "tab:orange")}
MARKERS = ("o", "s", "^", "D", "v")
CONTROLLER_LABELS = {
    "hand_tuned": "Hand-tuned",
    "nsga_fast": "NSGA-II fast",
    "nsga_balanced": "NSGA-II balanced",
    "nsga_thorough": "NSGA-II thorough",
    "random_pick": "Random search pick",
}
CONTROLLER_COLORS = {
    "hand_tuned": "tab:gray",
    "nsga_fast": "tab:blue",
    "nsga_balanced": "tab:cyan",
    "nsga_thorough": "tab:purple",
    "random_pick": "tab:orange",
}
SNAPSHOT_GENS = (9, 19, 40)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def save(fig, path: Path) -> None:
    """Write the figure as PNG (for viewing) and PDF (vector, used in the report)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight",
                metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    print(f"wrote {path} and {path.with_suffix('.pdf').name}")


def search_runs(results: Path) -> dict[str, dict[int, Path]]:
    runs: dict[str, dict[int, Path]] = {m: {} for m in METHODS}
    for d in sorted(results.iterdir()):
        m = re.fullmatch(r"(nsga|random)_s(\d+)", d.name)
        if m and (d / "generations.csv").exists():
            runs[m.group(1)][int(m.group(2))] = d
    return runs


def hypervolume(runs, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    rows = []
    for method, seeds in runs.items():
        label, color = METHODS[method]
        for k, (seed, d) in enumerate(sorted(seeds.items())):
            gens = read_csv(d / "generations.csv")
            ax.plot([int(g["flights"]) for g in gens], [float(g["hypervolume"]) for g in gens],
                    color=color, marker=MARKERS[k % len(MARKERS)], markevery=5, markersize=4,
                    label=f"{label}, seed {seed}")
            cands = read_csv(d / "candidates.csv")
            row = {"method": method, "seed": seed}
            for g in gens:
                if int(g["gen"]) in SNAPSHOT_GENS:
                    row[f"hv_at_{int(g['flights'])}_flights"] = round(float(g["hypervolume"]), 4)
            last = gens[-1]
            row.update({
                "flights": int(last["flights"]),
                "candidates": int(last["candidates"]),
                "candidates_no_failure": sum(c["feasible"] == "True" for c in cands),
                "front_size": int(last["front_size"]),
                "best_coverage": round(float(last["best_coverage"]), 4),
                "best_time_ratio": round(float(last["best_time_ratio"]), 4),
            })
            rows.append(row)
    ax.set_xlabel("flights flown")
    ax.set_ylabel("hypervolume (search walls)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, out / "hypervolume.png")
    write_csv(out / "tables" / "search_summary.csv", rows)


def val_dir(results: Path, method: str) -> Path | None:
    full = results / f"{VAL_SET}_{method}_s0-1-2"
    if (full / "summary.csv").exists():
        return full
    prov = sorted(results.glob(f"{VAL_SET}_provisional_{method}_s*"))
    prov = [p for p in prov if (p / "summary.csv").exists()]
    return prov[-1] if prov else None


def fronts(runs, results: Path, out: Path) -> None:
    vals = {m: val_dir(results, m) for m in METHODS}
    have_val = any(vals.values())
    fig, ax = plt.subplots(figsize=(5.5, 4))
    front_rows = []
    for method, seeds in runs.items():
        label, color = METHODS[method]
        for k, (seed, d) in enumerate(sorted(seeds.items())):
            pts = read_csv(d / "pareto.csv")
            ax.scatter([float(p["f_time_ratio"]) for p in pts],
                       [float(p["mean_coverage"]) for p in pts], color=color,
                       marker=MARKERS[k % len(MARKERS)], s=22, label=f"{label}, seed {seed}")
            for p in pts:
                front_rows.append({"method": method, "seed": seed, "cand": int(p["cand"]),
                                   **{n: float(p[n]) for n in Params.names()},
                                   "search_coverage": float(p["mean_coverage"]),
                                   "search_time_ratio": float(p["f_time_ratio"]),
                                   "search_mean_time_s": float(p["mean_time"])})
    ax.set_title("Pareto fronts on the search walls")
    ax.set_xlabel("mean time / time limit")
    ax.set_ylabel("mean window coverage")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    if front_rows:
        write_csv(out / "tables" / "pareto_fronts.csv", front_rows)
    save(fig, out / "fronts.png")

    if have_val:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        hand = None
        pick_rows = []
        for method, d in vals.items():
            if d is None:
                continue
            label, color = METHODS[method]
            summ = read_csv(d / "summary.csv")
            for s in summ:
                if s["setting"] == "hand_tuned":
                    hand = s
            cands = [s for s in summ if s["setting"] != "hand_tuned"]
            ok = [s for s in cands if int(s["val_fail"]) == 0]
            bad = [s for s in cands if int(s["val_fail"]) > 0]
            ax.scatter([float(s["val_time_ratio"]) for s in ok],
                       [float(s["val_coverage"]) for s in ok], color=color, s=22,
                       label=f"{label}, no failures")
            ax.scatter([float(s["val_time_ratio"]) for s in bad],
                       [float(s["val_coverage"]) for s in bad], facecolors="none",
                       edgecolors=color, s=22, label=f"{label}, some failures")
            choice = json.loads((d / "choice.json").read_text())
            for name, p in choice["picks"].items():
                if p is None:
                    pick_rows.append({"method": method, "pick": name, "setting": "none"})
                    continue
                s = next(r for r in summ if r["setting"] == p["setting"])
                ax.annotate(f"{method} {name}", (float(s["val_time_ratio"]),
                                                 float(s["val_coverage"])),
                            fontsize=7, xytext=(4, -10), textcoords="offset points")
                pick_rows.append({
                    "method": method, "pick": name, "setting": p["setting"],
                    "branch": p.get("branch", ""), "provisional": choice["provisional"],
                    **{n: float(p["params"][n]) for n in Params.names()},
                    "val_fail": int(s["val_fail"]), "val_coverage": float(s["val_coverage"]),
                    "val_time_ratio": float(s["val_time_ratio"]), "val_time_s": float(s["val_time"]),
                })
        if hand is not None:
            ax.axhline(float(hand["val_coverage"]), color="gray", linestyle="--",
                       label="hand-tuned coverage")
            pick_rows.append({"method": "hand", "pick": "hand_tuned", "setting": "hand_tuned",
                              **{n: float(hand[n]) for n in Params.names()},
                              "val_fail": int(hand["val_fail"]),
                              "val_coverage": float(hand["val_coverage"]),
                              "val_time_ratio": float(hand["val_time_ratio"]),
                              "val_time_s": float(hand["val_time"])})
        ax.set_title("Pareto-front settings on the validation walls")
        ax.set_xlabel("mean time / time limit")
        ax.set_ylabel("mean window coverage")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        if pick_rows:
            keys = list(dict.fromkeys(k for r in pick_rows for k in r))
            write_csv(out / "tables" / "val_picks.csv", [{k: r.get(k, "") for k in keys}
                                                         for r in pick_rows])
        save(fig, out / "validation.png")
    else:
        print(f"skip: no {VAL_SET} validation run in {results}, no validation figure")


def final_test(results: Path, out: Path) -> None:
    path = results / "final_test" / "summary.csv"
    if not path.exists():
        print(f"skip: {path} not found, no final test figure or table")
        return
    summ = [r for r in read_csv(path) if r["setting"]]
    controllers = list(dict.fromkeys(r["controller"] for r in summ))
    test_set = next(r["set"] for r in summ)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    width = 0.8 / len(controllers)
    panels = (("fail rate", lambda r: int(r["fail"]) / int(r["flights"])),
              ("window coverage", lambda r: float(r["coverage"])),
              ("mean time per wall (s)", lambda r: float(r["time"])))
    for ax, (title, value) in zip(axes, panels):
        for k, c in enumerate(controllers):
            ys = []
            for g in GUST_LEVELS:
                r = next(r for r in summ if r["controller"] == c and r["set"] == test_set
                         and r["gust"] == g and r["wall_type"] == "all")
                ys.append(value(r))
            ax.bar([i + k * width for i in range(len(GUST_LEVELS))], ys, width,
                   color=CONTROLLER_COLORS.get(c), label=CONTROLLER_LABELS.get(c, c))
        ax.set_xticks([i + 0.4 - width / 2 for i in range(len(GUST_LEVELS))], GUST_LEVELS)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    save(fig, out / "final_test.png")
    rows = [{"controller": r["controller"], "setting": r["setting"], "set": r["set"],
             "wall_type": r["wall_type"], "gust": r["gust"], "flights": int(r["flights"]),
             "fail": int(r["fail"]), "coverage": round(float(r["coverage"]), 4),
             "time_ratio": round(float(r["time_ratio"]), 4), "time_s": round(float(r["time"]), 1)}
            for r in summ if r["gust"] == "all"]
    write_csv(out / "tables" / "final_test.csv", rows)


def settings_table(results: Path, out: Path) -> None:
    rows = [{"setting": n, "low": BOUNDS[n][0], "high": BOUNDS[n][1],
             "hand_tuned": getattr(HAND_TUNED, n)} for n in Params.names()]
    d = val_dir(results, "nsga")
    if d is not None:
        choice = json.loads((d / "choice.json").read_text())
        for name, p in choice["picks"].items():
            if p is not None:
                for r in rows:
                    r[f"nsga_{name}"] = round(float(p["params"][r["setting"]]), 4)
    write_csv(out / "tables" / "settings.csv", rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Make the report figures and tables from saved results.")
    ap.add_argument("--results", default="results/round2", help="folder with the saved runs")
    ap.add_argument("--out", default="results/figures", help="where the figures and tables go")
    a = ap.parse_args()
    results, out = Path(a.results), Path(a.out)
    runs = search_runs(results)
    if not any(runs.values()):
        raise SystemExit(f"no search runs found in {results}")
    hypervolume(runs, out)
    fronts(runs, results, out)
    final_test(results, out)
    settings_table(results, out)


if __name__ == "__main__":
    main()
