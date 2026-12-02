import argparse
import csv
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pybullet

sys.path.insert(0, str(Path(__file__).resolve().parent))

import wallsweep.conditions as condmod
import wallsweep.fly as flymod
import wallsweep.world as worldmod
from wallsweep.adapter import SWEEP_HZ
from wallsweep.conditions import VAL_SET
from wallsweep.controller import BAND, STANDOFF, Params
from wallsweep.nsga import _quiet
from wallsweep.scoring import Scorer
from wallsweep.validate import val_conditions
from wallsweep.world import FacadeAviary
from spray_gating import WindowDetector, resolve

DEFAULT_SETTINGS = (
    "hand_tuned",
    "nsga:s0:1813=NSGA fast, final pooled val2",
    "nsga:s0:1567=NSGA balanced, final pooled val2",
    "nsga:s1:1886=NSGA thorough, final pooled val2",
    "random:s1:994=Random, final pooled val2",
)
SAVED = {"nsga": "val2_nsga_s0-1-2", "random": "val2_random_s0-1-2"}
CHECK = ("coverage", "raw_coverage", "time", "T_max", "failure", "completed", "end_state",
         "min_standoff", "rms_standoff", "ledges")
PRESET = "good"
N_WALLS = 50
N_DET_SEEDS = 3
BASE_PUSH = worldmod.SPRAY_PUSH_N
DEFAULT_SCALES = (1.01, 0.99)
MODES = ("normal", "switch", "control")

FIELDS = (
    "setting", "source", "wall", "gust", "mode", "det_seed", "push_scale", "preset", "error_model",
    "failure", "completed", "end_state", "coverage", "raw_coverage", "gated_coverage",
    "gated_raw_coverage", "time", "T_max", "time_ratio", "min_standoff", "rms_standoff", "ledges",
    "err_mean", "err_max", "band_frac", "band_s", "spray_s", "push_s", "push_frac", "switches", "run_s",
)


class GatedAviary(FacadeAviary):
    mode = "normal"
    det_seed = 0
    error_model = "correlated"
    wall = 0
    scale = 1.0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.detector = None
        if self.mode == "switch":
            self.detector = WindowDetector.preset(PRESET, self.facade, seed=[self.wall, self.det_seed],
                                                  error_model=self.error_model)
        self.nozzle = False
        self.switches = 0
        self.push_ticks = 0
        self.spray_ticks = 0

    def reset(self, seed=None, options=None):
        out = super().reset(seed=seed, options=options)
        if getattr(self, "detector", None) is not None:
            self.detector.reset()
        self.nozzle = False
        return out

    def step(self, action):
        if self.detector is None:
            new = bool(self.spraying)
        else:
            _, v, z = self.facade.to_local(self.pos[0])
            _, vv, vz = self.facade.to_local(self.vel[0])
            glass = self.detector.step(self.sim_time, v, z, vv, vz)
            new = bool(self.spraying) and bool(glass)
        self.switches += new != self.nozzle
        self.nozzle = new
        self.push_ticks += new
        self.spray_ticks += bool(self.spraying)
        return super().step(action)

    def _physics(self, rpm, nth_drone):
        if self.mode == "control":
            worldmod.SPRAY_PUSH_N = BASE_PUSH * self.scale
            try:
                super()._physics(rpm, nth_drone)
            finally:
                worldmod.SPRAY_PUSH_N = BASE_PUSH
            return
        if self.detector is None:
            return super()._physics(rpm, nth_drone)
        keep = self.spraying
        self.spraying = self.nozzle
        try:
            super()._physics(rpm, nth_drone)
        finally:
            self.spraying = keep


class PairScorer(Scorer):
    last = None

    def __init__(self, facade):
        super().__init__(facade)
        self.gated = Scorer(facade)
        PairScorer.last = self

    def update(self, env, t):
        super().update(env, t)
        keep = env.spraying
        env.spraying = env.nozzle
        try:
            self.gated.update(env, t)
        finally:
            env.spraying = keep


def make_env(self, gui=False):
    return GatedAviary(self.facade, gusts=condmod.Gusts(self.gust_level, seed=self.gust_seed),
                       hose=self.hose, gui=gui, noise_seed=self.noise_seed,
                       glass_dropout=self.glass_dropout)


def job(args):
    name, source, x, index, mode, det_seed, error_model, scale = args
    condmod.Conditions.make_env = make_env
    flymod.Scorer = PairScorer
    worldmod.SPRAY_PUSH_N = BASE_PUSH
    GatedAviary.mode = mode
    GatedAviary.det_seed = det_seed
    GatedAviary.error_model = error_model
    GatedAviary.wall = index
    GatedAviary.scale = scale
    cond = val_conditions(index)
    assert cond.set == VAL_SET
    base = {"setting": name, "source": source, "wall": index, "gust": cond.gust_level, "mode": mode,
            "det_seed": det_seed if mode == "switch" else "", "push_scale": scale,
            "preset": PRESET if mode == "switch" else "",
            "error_model": error_model if mode == "switch" else ""}
    envs, stand = [], []

    def hook(env, t, a, est):
        if not envs:
            envs.append(env)
        if a.spraying:
            stand.append(-float(env.facade.to_local(env.pos[0])[0]))

    t0 = time.perf_counter()
    try:
        f = flymod.fly(Params.from_vector(x), cond, on_sweep_step=hook)
    except (pybullet.error, ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        return {**base, "failure": f"error:{type(e).__name__}:{e}", "completed": False,
                "end_state": "error", "run_s": time.perf_counter() - t0}
    s = f.score
    g = PairScorer.last.gated.finish(s.elapsed, f.completed)
    env = envs[0] if envs else None
    err = np.abs(np.array(stand) - STANDOFF)
    dt = 1.0 / env.PYB_FREQ * env.PYB_STEPS_PER_CTRL if env is not None else math.nan
    return {
        **base, "failure": s.failure or "", "completed": f.completed, "end_state": f.end_state,
        "coverage": s.coverage, "raw_coverage": s.raw_coverage, "gated_coverage": g.coverage,
        "gated_raw_coverage": g.raw_coverage, "time": s.time, "T_max": s.T_max,
        "time_ratio": s.time / s.T_max, "min_standoff": f.min_standoff,
        "rms_standoff": f.rms_standoff_error, "ledges": f.ledges_logged,
        "err_mean": float(err.mean()) if len(err) else math.nan,
        "err_max": float(err.max()) if len(err) else math.nan,
        "band_frac": f.in_band_fraction if f.in_band_fraction is not None else math.nan,
        "band_s": f.in_band_steps / SWEEP_HZ, "spray_s": f.spray_steps / SWEEP_HZ,
        "push_s": env.push_ticks * dt if env else math.nan,
        "push_frac": env.push_ticks / env.spray_ticks if env and env.spray_ticks else math.nan,
        "switches": env.switches if env else 0, "run_s": time.perf_counter() - t0,
    }


def saved_rows(results, name):
    if name == "hand_tuned":
        files, key = list(SAVED.values()), "hand_tuned"
    else:
        method, seed, cand = name.split(":")
        files, key = [SAVED[method]], f"{seed}:{cand}"
    out = []
    for folder in files:
        path = results / folder / "flights.csv"
        with open(path, newline="") as fh:
            out += [(path, r) for r in csv.DictReader(fh) if r["setting"] == key]
    return out


def as_csv(v):
    return "" if v is None else str(v)


def as_row(r):
    out = {k: as_csv(r.get(k)) for k in FIELDS}
    if not out["push_scale"]:
        out["push_scale"] = "1.0"
    return out


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def row_key(r):
    mode = r["mode"]
    return (r["setting"], int(r["wall"]), mode, str(r["det_seed"]) if mode == "switch" else "",
            float(r["push_scale"]) if mode == "control" else 1.0)


def job_key(j):
    name, _, _, index, mode, det_seed, _, scale = j
    return (name, index, mode, str(det_seed) if mode == "switch" else "",
            float(scale) if mode == "control" else 1.0)


def tag(r):
    if r["mode"] == "control":
        return f"x{float(r['push_scale']):g}"
    return r["mode"]


def check_normal(rows, results, names, walls):
    bad, n = [], 0
    for name in names:
        saved = [(p, r) for p, r in saved_rows(results, name) if int(r["wall"]) in walls]
        mine = {int(r["wall"]): r for r in rows if r["setting"] == name and r["mode"] == "normal"
                and int(r["wall"]) in walls}
        have = {int(r["wall"]) for _, r in saved}
        if have != set(mine):
            bad.append((name, "walls", sorted(have ^ set(mine))))
        for path, r in saved:
            m = mine.get(int(r["wall"]))
            if m is None:
                continue
            n += 1
            diff = [k for k in CHECK if as_csv(m.get(k)) != r[k]]
            if diff:
                bad.append((name, int(r["wall"]), path.parent.name,
                            {k: (r[k], as_csv(m.get(k))) for k in diff}))
    return n, bad


def nmean(vals):
    vals = [num(v) for v in vals]
    vals = [v for v in vals if not math.isnan(v)]
    return float(np.mean(vals)) if vals else math.nan


def nmax(vals):
    vals = [num(v) for v in vals]
    vals = [v for v in vals if not math.isnan(v)]
    return max(vals) if vals else math.nan


def mode_tags(rows):
    seen = {tag(r) for r in rows}
    scales = sorted((t for t in seen if t.startswith("x")), key=lambda t: -float(t[1:]))
    return [t for t in ("normal", "switch") if t in seen] + scales


def summarize(rows, names, tags):
    out = []
    for name in names:
        for t in tags:
            rs = [r for r in rows if r["setting"] == name and tag(r) == t]
            if not rs:
                continue
            ok = [r for r in rs if not r["failure"]]
            seeds = sorted({r["det_seed"] for r in rs})
            fails = [sum(1 for r in rs if r["det_seed"] == s and r["failure"]) for s in seeds]
            out.append({
                "setting": name, "mode": t, "flights": len(rs), "runs": len(seeds),
                "fails": fails, "fail_walls": sorted({int(r["wall"]) for r in rs if r["failure"]}),
                "err_mean": nmean([r["err_mean"] for r in ok]),
                "err_max": nmax([r["err_max"] for r in ok]),
                "band": nmean([r["band_frac"] for r in ok]),
                "band_s": nmean([r["band_s"] for r in ok]),
                "coverage": nmean([r["coverage"] or 0.0 for r in rs]),
                "gated": nmean([r["gated_coverage"] or 0.0 for r in rs]),
                "time": nmean([r["time"] for r in rs]),
                "push": nmean([r["push_frac"] for r in ok]),
                "switches": nmean([r["switches"] for r in ok]),
            })
    return out


def outcome(r):
    return (bool(r["failure"]), r["completed"])


def outcome_changes(rows, names, tags):
    changes = []
    for name in names:
        normal = {r["wall"]: r for r in rows if r["setting"] == name and r["mode"] == "normal"}
        for t in tags:
            if t == "normal":
                continue
            for r in rows:
                if r["setting"] != name or tag(r) != t:
                    continue
                a = normal.get(r["wall"])
                if a is not None and (a["failure"], a["completed"]) != (r["failure"], r["completed"]):
                    changes.append((t, name, int(r["wall"]), r["det_seed"], a["failure"] or "ok",
                                    r["failure"] or "ok", a["completed"], r["completed"]))
    return sorted(changes, key=lambda c: (c[0], c[1], c[2], c[3]))


def paired(rows, names, tags, by_setting=False):
    normal = {(r["setting"], r["wall"]): r for r in rows if r["mode"] == "normal" and r["setting"] in names}
    out = {}
    for t in tags:
        if t == "normal":
            continue
        groups = {}
        for r in rows:
            if tag(r) == t and (r["setting"], r["wall"]) in normal:
                groups.setdefault((r["setting"], r["wall"]), []).append(r)
        for unit, rs in groups.items():
            key = (t, unit[0]) if by_setting else t
            st = out.setdefault(key, {"walls": 0, "flipped": 0, "added": 0, "rescued": 0,
                                      "flights": 0, "flights_flipped": 0, "flights_added": 0,
                                      "flights_rescued": 0, "seed_flips": {}})
            a = normal[unit]
            fa = bool(a["failure"])
            flips = [outcome(r) != outcome(a) for r in rs]
            added = [not fa and bool(r["failure"]) for r in rs]
            rescued = [fa and not r["failure"] for r in rs]
            st["walls"] += 1
            st["flipped"] += any(flips)
            st["added"] += any(added)
            st["rescued"] += any(rescued)
            st["flights"] += len(rs)
            st["flights_flipped"] += sum(flips)
            st["flights_added"] += sum(added)
            st["flights_rescued"] += sum(rescued)
            for r, f in zip(rs, flips):
                st["seed_flips"][r["det_seed"]] = st["seed_flips"].get(r["det_seed"], 0) + f
    for st in out.values():
        st["per_seed"] = float(np.mean(list(st["seed_flips"].values()))) if st["seed_flips"] else math.nan
    return out


def fisher(a, n, b, m):
    from scipy.stats import fisher_exact
    return fisher_exact([[a, n - a], [b, m - b]]).pvalue


def report(rows, names, tags):
    stats = paired(rows, names, tags)
    per = paired(rows, names, tags, by_setting=True)
    print("\npaired per wall vs normal (a wall is one setting on one val2 wall; switch: flipped if "
          "any of its detector seeds flipped)")
    print(f"{'mode':<9}{'walls':>6}{'flipped':>9}{'per seed':>10}{'rate/flight':>13}"
          f"{'added':>7}{'rescued':>9}{'flt added':>11}{'flt rescued':>13}")
    for t in tags:
        if t not in stats:
            continue
        st = stats[t]
        print(f"{t:<9}{st['walls']:>6}{st['flipped']:>9}{st['per_seed']:>10.2f}"
              f"{st['flights_flipped'] / st['flights']:>13.3f}{st['added']:>7}{st['rescued']:>9}"
              f"{st['flights_added']:>11}{st['flights_rescued']:>13}")
    print("added/rescued: walls (any seed) where normal survived and this mode failed / the reverse; "
          "flt: same counted per flight")
    print("\nwalls flipped per setting (switch: any seed / mean per seed)")
    for name in names:
        cells = []
        for t in tags:
            st = per.get((t, name))
            if st is None:
                continue
            cells.append(f"{t} {st['flipped']}" + (f"/{st['per_seed']:.2f}" if t == "switch" else "")
                         + f" (+{st['added']} -{st['rescued']})")
        print(f"  {name:<14}" + "   ".join(cells))
    ctrl = [t for t in tags if t.startswith("x") and t in stats]
    if "switch" in stats and ctrl:
        sw = stats["switch"]
        cf = sum(stats[t]["flights_flipped"] for t in ctrl)
        cn = sum(stats[t]["flights"] for t in ctrl)
        print(f"\nrough Fisher exact test, flights flipped (treats flights as independent, which they "
              f"are not): switch {sw['flights_flipped']}/{sw['flights']} vs control {cf}/{cn}, "
              f"p = {fisher(sw['flights_flipped'], sw['flights'], cf, cn):.3g}")
        seeds = sorted(sw["seed_flips"])
        for s in seeds:
            k = sw["seed_flips"][s]
            print(f"  switch seed {s} alone: {k}/{sw['walls']} walls vs control {cf}/{cn}, "
                  f"p = {fisher(k, sw['walls'], cf, cn):.3g}")
    return stats


def plot(summary, names, labels, path, error_model, tags, per):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("fails", "failed flights (switch: mean per detector seed)", 1, lambda s: float(np.mean(s["fails"]))),
        ("err_mean", "mean standoff error (cm)", 100, None),
        ("err_max", "worst standoff error (cm)", 100, None),
        ("band", "spray time in 25-35 cm band (%)", 100, None),
        ("coverage", "coverage (%), hatched = gated by detector", 100, None),
        ("time", "flight time (s)", 1, None),
        ("flips", "walls with outcome flipped vs normal\n(switch: mean per seed, outline = any seed)", 1, None),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    xs = np.arange(len(names))
    w = 0.8 / len(tags)
    palette = {"normal": "#4C72B0", "switch": "#DD8452"}
    extra = ["#55A868", "#8172B3", "#C44E52", "#937860"]
    colors = {t: palette.get(t) or extra[k % len(extra)] for k, t in enumerate(t for t in tags if t not in palette)}
    colors.update({t: palette[t] for t in tags if t in palette})
    for ax, (key, title, scale, fn) in zip(axes.flat, panels):
        for k, t in enumerate(tags):
            off = (k - (len(tags) - 1) / 2) * w
            if key == "flips":
                if t == "normal":
                    continue
                vals = [per[(t, n)]["per_seed"] if (t, n) in per else math.nan for n in names]
                anyv = [per[(t, n)]["flipped"] if (t, n) in per else math.nan for n in names]
                ax.bar(xs + off, vals, w, color=colors[t], label=t)
                if t == "switch":
                    ax.bar(xs + off, anyv, w, color="none", edgecolor=colors[t], linewidth=1.2)
                continue
            vals = []
            for n in names:
                s = next((s for s in summary if s["setting"] == n and s["mode"] == t), None)
                vals.append(math.nan if s is None else scale * (fn(s) if fn else s[key]))
            ax.bar(xs + off, vals, w, color=colors[t], label=t)
            if key == "coverage":
                gv = [scale * s["gated"] if (s := next((s for s in summary if s["setting"] == n
                                                        and s["mode"] == t), None)) else math.nan
                      for n in names]
                ax.bar(xs + off, gv, w * 0.5, color="none", edgecolor="black", hatch="///", linewidth=0.6)
                lo = np.nanmin(gv + vals)
                ax.set_ylim(max(0, lo - 5), 100)
            if key == "time":
                ax.set_ylim(0, None)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(xs, labels, rotation=20, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    axes.flat[6].legend(fontsize=8)
    axes.flat[7].axis("off")
    fig.suptitle(f"Spray push: always on (normal), switched by the {PRESET} window detector "
                 f"({error_model} errors, {N_DET_SEEDS} detector seeds), and always on with force scaled "
                 f"({', '.join(t for t in tags if t.startswith('x'))}) as a chaos control, {VAL_SET} walls")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")


def run(pool, jobs, label):
    t0 = time.perf_counter()
    rows = []
    for k, r in enumerate(pool.map(job, jobs, chunksize=1), 1):
        rows.append(as_row(r))
        if k % 50 == 0 or k == len(jobs):
            print(f"  {label}: {k}/{len(jobs)} flights, {time.perf_counter() - t0:.0f} s", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Spray push test: fly settings on val2 walls with the spray push always on while "
                    "spraying (normal), switched by the window detector (switch), and always on with "
                    "its force scaled by a tiny factor (control). Rows already in the output CSV are reused.")
    ap.add_argument("--settings", nargs="+", default=list(DEFAULT_SETTINGS))
    ap.add_argument("--walls", type=int, nargs="+", default=list(range(N_WALLS)))
    ap.add_argument("--det-seeds", type=int, default=N_DET_SEEDS)
    ap.add_argument("--scales", type=float, nargs="+", default=list(DEFAULT_SCALES))
    ap.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    ap.add_argument("--error-model", choices=("correlated", "independent"), default="correlated")
    ap.add_argument("--fresh", action="store_true", help="ignore rows already in the output CSV")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/push_test")
    a = ap.parse_args(argv)
    results = Path(a.results)
    out = Path(a.out)
    settings = [resolve(s, results) for s in a.settings]
    names = [n for n, _, _ in settings]
    labels = [n if n == "hand_tuned" else f"{n}\n{s.split(';')[0].split(',')[0]}" for n, _, s in settings]

    rows = []
    csv_path = out.with_suffix(".csv")
    if csv_path.exists() and not a.fresh:
        with open(csv_path, newline="") as fh:
            rows = [as_row(r) for r in csv.DictReader(fh)]
        print(f"loaded {len(rows)} rows from {csv_path}", flush=True)
    have = {row_key(r) for r in rows}

    def todo(jobs):
        return [j for j in jobs if job_key(j) not in have]

    jobs = {
        "normal": [(n, src, x, i, "normal", 0, a.error_model, 1.0) for n, x, src in settings for i in a.walls],
        "switch": [(n, src, x, i, "switch", s, a.error_model, 1.0)
                   for n, x, src in settings for i in a.walls for s in range(a.det_seeds)],
        "control": [(n, src, x, i, "control", 0, a.error_model, f)
                    for f in a.scales for n, x, src in settings for i in a.walls],
    }
    jobs = {m: todo(jobs[m]) if m in a.modes else [] for m in MODES}
    print(f"to fly: {len(jobs['normal'])} normal + {len(jobs['switch'])} switch + {len(jobs['control'])} "
          f"control {VAL_SET} flights ({len(settings)} settings x {len(a.walls)} walls, "
          f"{a.det_seeds} detector seeds, scales {a.scales}, {PRESET} detector, {a.error_model} errors)",
          flush=True)
    with ProcessPoolExecutor(a.workers, initializer=_quiet) as pool:
        if jobs["normal"]:
            rows += run(pool, jobs["normal"], "normal")
        if "normal" in a.modes:
            n, bad = check_normal(rows, results, names, set(a.walls))
            if bad:
                for b in bad[:20]:
                    print("MISMATCH", b)
                sys.exit(f"normal mode does not reproduce the saved {VAL_SET} flights: "
                         f"{len(bad)} mismatches out of {n} saved rows; other modes not run")
            print(f"normal mode reproduces the saved pooled {VAL_SET} flights exactly: {n}/{n} saved rows "
                  f"match on {', '.join(CHECK)}", flush=True)
        if jobs["switch"]:
            rows += run(pool, jobs["switch"], "switch")
        if jobs["control"]:
            rows += run(pool, jobs["control"], "control")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    walls = {str(i) for i in a.walls}
    rows = [r for r in rows if r["wall"] in walls and r["setting"] in names]
    tags = mode_tags(rows)
    summary = summarize(rows, names, tags)
    print()
    print(f"{'setting':<14}{'mode':<8}{'fails':>10}{'err mean cm':>12}{'worst cm':>9}{'band %':>8}"
          f"{'band s':>8}{'cov %':>8}{'gated %':>8}{'time s':>8}{'push %':>8}{'switches':>9}")
    for s in summary:
        print(f"{s['setting']:<14}{s['mode']:<8}{','.join(map(str, s['fails'])):>10}"
              f"{100 * s['err_mean']:>12.2f}{100 * s['err_max']:>9.1f}{100 * s['band']:>8.1f}"
              f"{s['band_s']:>8.1f}{100 * s['coverage']:>8.2f}{100 * s['gated']:>8.2f}{s['time']:>8.1f}"
              f"{100 * s['push']:>8.1f}{s['switches']:>9.0f}")
    print("fails: count per run (switch: per detector seed); standoff error and band over flights "
          "that did not fail; coverage and time over all flights (failed: coverage 0, time T_max)")
    changes = outcome_changes(rows, names, tags)
    print(f"\nfailure or completion outcome changes vs normal: {len(changes)}")
    for c in changes:
        seed = f" detector seed {c[3]}" if c[0] == "switch" else ""
        print(f"  {c[0]} {c[1]} wall {c[2]}{seed}: {c[4]} -> {c[5]}, completed {c[6]} -> {c[7]}")
    for s in summary:
        if s["fail_walls"]:
            print(f"  {s['setting']} {s['mode']} failed walls: {s['fail_walls']}")
    report(rows, names, tags)
    per = paired(rows, names, tags, by_setting=True)
    plot(summary, names, labels, out.with_suffix(".png"), a.error_model, tags, per)
    print(f"\nwrote {csv_path}, {out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
