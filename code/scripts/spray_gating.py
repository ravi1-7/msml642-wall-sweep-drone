import argparse
import csv
import hashlib
import math
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pybullet

import wallsweep.fly as flymod
from wallsweep.adapter import PID_HZ
from wallsweep.conditions import VAL_SET
from wallsweep.controller import HAND_TUNED, Params
from wallsweep.nsga import _quiet
from wallsweep.scoring import BAND, CELL_M, FOOTPRINT_M, Scorer, cleanable_map
from wallsweep.validate import val_conditions

SETTINGS = {
    "hand_tuned": "HAND_TUNED from controller.py",
    "nsga:s0:1813": "NSGA s0:1813, fast and thorough pick, provisional seed 0 val2",
    "nsga:s0:1567": "NSGA s0:1567, balanced pick, provisional seed 0 val2",
    "random:s0:1199": "random search s0:1199, pick, provisional seed 0 val2",
}

PRESETS = {
    "perfect": dict(delay=0.0, miss=0.0, false_alarm=0.0, blur=0.0, lookahead=0.0, run=0.0, misread=0.0),
    "good": dict(delay=0.1, miss=0.05, false_alarm=0.02, blur=0.02, lookahead=0.05, run=0.3, misread=0.02),
    "poor": dict(delay=0.2, miss=0.15, false_alarm=0.08, blur=0.04, lookahead=0.0, run=0.6, misread=0.08),
}
ERROR_MODELS = ("correlated", "independent")

N_SEEDS = 5
N_WALLS = 50
DT = 1.0 / PID_HZ
MIN_LOOK_SPEED = 0.02
PASS_GAP = 0.2
LOG_COLS = ("t", "u", "v", "z", "vv", "vz", "active")
STATS = ("win_ticks", "missed_ticks", "off_ticks", "false_alarm_ticks", "passes", "rerolls", "merged_gaps")

FIELDS = (
    "setting", "source", "params_sha", "wall", "gust", "preset", "delay_s", "miss", "false_alarm",
    "blur_cm", "lookahead_cm", "failed", "failure", "completed", "scored_raw_coverage", "replay_ok",
    "n_seeds", "coverage_always", "coverage_gated_mean", "coverage_gated_sd",
    "coverage_lost_pp_mean", "coverage_lost_pp_sd", "liquid_always_s", "liquid_gated_s_mean",
    "liquid_gated_s_sd", "liquid_saved_pct_mean", "liquid_saved_pct_sd", "wasted_always_s",
    "wasted_gated_s_mean", "wasted_gated_s_sd", "error_model", "run_s", "misread", "miss_run",
) + STATS


def run_miss_rate(miss, misread):
    return 1 - (1 - miss) / (1 - misread) if misread > 0 else miss


class WindowDetector:
    def __init__(self, facade, delay=0.0, miss=0.0, false_alarm=0.0, blur=0.0, lookahead=0.0,
                 run=0.0, misread=0.0, error_model="correlated", seed=0):
        if error_model not in ERROR_MODELS:
            raise ValueError(f"unknown error model {error_model}")
        self.delay = delay
        self.miss = miss
        self.false_alarm = false_alarm
        self.blur = blur
        self.lookahead = lookahead
        self.run = run
        self.misread = misread
        self.error_model = error_model
        self.miss_run = run_miss_rate(miss, misread)
        self.rng = np.random.default_rng(seed)
        h = FOOTPRINT_M / 2
        glass = [b for b in facade.boxes if b.kind == "glass"]
        self.centers = np.array([[b.center[1], b.center[2]] for b in glass], dtype=float).reshape(-1, 2)
        self.halves = np.array([[b.half[1] + h, b.half[2] + h] for b in glass], dtype=float).reshape(-1, 2)
        self.reset()

    @classmethod
    def preset(cls, name, facade, seed=0, error_model="correlated"):
        return cls(facade, seed=seed, error_model=error_model, **PRESETS[name])

    def reset(self):
        self._buf = deque()
        self._state = False
        self._chains = {}
        n = len(self.centers)
        self._last_on = np.full(n, -np.inf)
        self._roll = np.zeros(n, dtype=bool)
        self._npass = np.zeros(n, dtype=int)
        self.stats = dict.fromkeys(STATS, 0)

    def margins(self, v, z):
        v = np.atleast_1d(np.asarray(v, dtype=float))
        z = np.atleast_1d(np.asarray(z, dtype=float))
        if not len(self.centers):
            return np.full((len(v), 1), -np.inf)
        dv = np.abs(v[:, None] - self.centers[:, 0]) - self.halves[:, 0]
        dz = np.abs(z[:, None] - self.centers[:, 1]) - self.halves[:, 1]
        inside = -np.maximum(dv, dz)
        outside = -np.hypot(np.maximum(dv, 0.0), np.maximum(dz, 0.0))
        return np.where((dv <= 0) & (dz <= 0), inside, outside)

    def margin(self, v, z):
        return self.margins(v, z).max(axis=1)

    def _run_length(self, on, rate):
        q_off = min(1.0, DT / self.run) if self.run > 0 else 1.0
        q_on = min(1.0, q_off * rate / (1 - rate))
        return int(self.rng.geometric(q_off if on else q_on))

    def _chain(self, key, rate, n):
        out = np.zeros(n, dtype=bool)
        if rate <= 0:
            return out
        if key in self._chains:
            on, rem = self._chains[key]
        else:
            on = bool(self.rng.random() < rate)
            rem = self._run_length(on, rate)
        i = 0
        while i < n:
            k = min(rem, n - i)
            out[i:i + k] = on
            i += k
            rem -= k
            if rem == 0:
                on = not on
                rem = self._run_length(on, rate)
        self._chains[key] = (on, rem)
        return out

    def _passes(self, t, on):
        mis = np.zeros(on.shape, dtype=bool)
        for k in range(len(self.centers)):
            idx = np.flatnonzero(on[:, k])
            if not len(idx):
                continue
            tk = t[idx]
            gap = tk - np.concatenate(([self._last_on[k]], tk[:-1]))
            start = gap - DT >= PASS_GAP - 1e-9
            n_start = int(start.sum())
            rolls = np.concatenate(([self._roll[k]], self.rng.random(n_start) < self.misread))
            mis[idx, k] = rolls[np.cumsum(start)]
            self.stats["passes"] += n_start
            self.stats["rerolls"] += n_start - int(self._npass[k] == 0 and n_start > 0)
            self.stats["merged_gaps"] += int(((gap > 1.5 * DT) & ~start).sum())
            self._npass[k] += n_start
            self._roll[k] = rolls[-1]
            self._last_on[k] = tk[-1]
        return mis

    def read(self, t, v, z, vv, vz):
        t, v, z, vv, vz = (np.atleast_1d(np.asarray(a, dtype=float)) for a in (t, v, z, vv, vz))
        speed = np.hypot(vv, vz)
        scale = np.where(speed > MIN_LOOK_SPEED, self.lookahead / np.maximum(speed, 1e-9), 0.0)
        ms = self.margins(v + vv * scale, z + vz * scale)
        m = ms.max(axis=1)
        p = np.clip(0.5 + m / (2 * self.blur), 0.0, 1.0) if self.blur > 0 else (m >= 0).astype(float)
        if self.error_model == "independent":
            u = self.rng.random((3, len(v)))
            seen = u[0] < p
            r = np.where(seen, u[1] >= self.miss, u[2] < self.false_alarm)
        else:
            seen = self.rng.random(len(v)) < p
            missing = self._chain("miss", self.miss_run, len(v))
            alarm = self._chain("false_alarm", self.false_alarm, len(v))
            if len(self.centers):
                on = ms > -self.blur if self.blur > 0 else ms >= 0
                missing = missing | self._passes(t, on)[np.arange(len(v)), ms.argmax(axis=1)]
            r = np.where(seen, ~missing, alarm)
        self.stats["win_ticks"] += int(seen.sum())
        self.stats["missed_ticks"] += int((seen & ~r).sum())
        self.stats["off_ticks"] += int((~seen).sum())
        self.stats["false_alarm_ticks"] += int((~seen & r).sum())
        return r

    def gate(self, t, v, z, vv, vz):
        t = np.asarray(t, dtype=float)
        r = self.read(t, v, z, vv, vz)
        k = np.searchsorted(t, t - self.delay + 1e-9, side="right") - 1
        return np.where(k >= 0, r[np.maximum(k, 0)], False)

    def step(self, t, v, z, vv, vz):
        self._buf.append((t, bool(self.read(t, v, z, vv, vz)[0])))
        while self._buf and self._buf[0][0] <= t - self.delay + 1e-9:
            self._state = self._buf.popleft()[1]
        return self._state


class RecordingScorer(Scorer):
    last = None

    def __init__(self, facade):
        super().__init__(facade)
        self.log = []
        RecordingScorer.last = self

    def update(self, env, t):
        super().update(env, t)
        u, v, z = self.facade.to_local(env.pos[0])
        _, vv, vz = self.facade.to_local(env.vel[0])
        self.log.append((t, u, v, z, vv, vz, float(bool(env.spraying) and self.failure is None)))


def params_sha(x):
    return hashlib.sha256(",".join(f"{v:.12g}" for v in x).encode()).hexdigest()[:8]


def resolve(spec, results):
    name, _, desc = spec.partition("=")
    if name == "hand_tuned":
        x = [float(v) for v in HAND_TUNED.to_vector()]
        return name, x, desc or SETTINGS.get(name, "HAND_TUNED from controller.py")
    method, seed, cand = name.split(":")
    path = results / f"{method}_{seed}" / "pareto.csv"
    with open(path, newline="") as fh:
        row = next((r for r in csv.DictReader(fh) if r["cand"] == cand), None)
    if row is None:
        sys.exit(f"{name}: cand {cand} not in {path}")
    x = [float(row[n]) for n in Params.names()]
    base = desc or SETTINGS.get(name, f"{method} {seed}:{cand}")
    return name, x, f"{base}; params from {path}"


def log_path(logs, name, x, index):
    return logs / f"{name.replace(':', '_')}_{params_sha(x)}_w{index}.npz"


def get_log(name, x, index, logs, reuse):
    path = log_path(logs, name, x, index)
    if reuse and path.exists():
        d = np.load(path)
        return {"log": d["log"], "cleaned": d["cleaned"], "failure": str(d["failure"]),
                "completed": bool(d["completed"]), "raw": float(d["raw"])}
    flymod.Scorer = RecordingScorer
    f = flymod.fly(Params.from_vector(x), val_conditions(index))
    rec = RecordingScorer.last
    out = {"log": np.array(rec.log, dtype=float).reshape(-1, len(LOG_COLS)),
           "cleaned": rec.cleaned.copy(), "failure": f.score.failure or "",
           "completed": f.completed, "raw": f.score.raw_coverage}
    logs.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def footprints(cmap, v, z):
    h = FOOTPRINT_M / 2
    n_z, n_v = cmap.cleanable.shape
    i0 = np.maximum(np.floor((z - h) / CELL_M), 0).astype(int)
    i1 = np.minimum(np.ceil((z + h) / CELL_M), n_z).astype(int)
    j0 = np.maximum(np.floor((v - h - cmap.v_min) / CELL_M), 0).astype(int)
    j1 = np.minimum(np.ceil((v + h - cmap.v_min) / CELL_M), n_v).astype(int)
    a = np.arange(4)
    ii, jj = i0[:, None] + a, j0[:, None] + a
    m = (ii < i1[:, None])[:, :, None] & (jj < j1[:, None])[:, None, :]
    ii = np.broadcast_to(np.minimum(ii, n_z - 1)[:, :, None], m.shape)
    jj = np.broadcast_to(np.minimum(jj, n_v - 1)[:, None, :], m.shape)
    return ii, jj, m


def cleaned_grid(cmap, fp, sel):
    ii, jj, m = fp
    m = m & sel[:, None, None]
    grid = np.zeros_like(cmap.cleanable)
    grid[ii[m], jj[m]] = True
    return grid & cmap.cleanable


def analyse(name, source, x, index, data, error_model):
    cond = val_conditions(index)
    facade = cond.facade
    log = data["log"]
    t, u, v, z, vv, vz, active = (log[:, k] for k in range(len(LOG_COLS)))
    active = active > 0.5
    cmap = cleanable_map(facade)
    n = int(cmap.cleanable.sum())
    fp = footprints(cmap, v, z)
    band = (BAND[0] <= -u) & (-u <= BAND[1])
    ii, jj, m = fp
    on_glass = (cmap.cleanable[ii, jj] & m).any(axis=(1, 2))

    def cov(sel):
        return cleaned_grid(cmap, fp, sel & band).sum() / n if n else math.nan

    always = cleaned_grid(cmap, fp, active & band)
    replay_ok = bool(np.array_equal(always, data["cleaned"]))
    cov_a = cov(active)
    liq_a = active.sum() * DT
    waste_a = (active & ~on_glass).sum() * DT
    rows = []
    for preset, cfg in PRESETS.items():
        cg, lg, wg, lost, saved = [], [], [], [], []
        stats = dict.fromkeys(STATS, 0)
        for s in range(N_SEEDS):
            det = WindowDetector.preset(preset, facade, seed=[index, s], error_model=error_model)
            g = det.gate(t, v, z, vv, vz) & active
            for key in STATS:
                stats[key] += det.stats[key]
            c = cov(g)
            liq = g.sum() * DT
            cg.append(c)
            lg.append(liq)
            wg.append((g & ~on_glass).sum() * DT)
            lost.append(100 * (cov_a - c))
            saved.append(100 * (1 - liq / liq_a) if liq_a > 0 else math.nan)
        rows.append({
            "setting": name, "source": source, "params_sha": params_sha(x), "wall": index,
            "gust": cond.gust_level, "preset": preset, "delay_s": cfg["delay"], "miss": cfg["miss"],
            "false_alarm": cfg["false_alarm"], "blur_cm": 100 * cfg["blur"],
            "lookahead_cm": 100 * cfg["lookahead"], "failed": bool(data["failure"]),
            "failure": data["failure"], "completed": data["completed"],
            "scored_raw_coverage": data["raw"], "replay_ok": replay_ok, "n_seeds": N_SEEDS,
            "coverage_always": cov_a, "coverage_gated_mean": float(np.mean(cg)),
            "coverage_gated_sd": float(np.std(cg)), "coverage_lost_pp_mean": float(np.mean(lost)),
            "coverage_lost_pp_sd": float(np.std(lost)), "liquid_always_s": liq_a,
            "liquid_gated_s_mean": float(np.mean(lg)), "liquid_gated_s_sd": float(np.std(lg)),
            "liquid_saved_pct_mean": float(np.mean(saved)), "liquid_saved_pct_sd": float(np.std(saved)),
            "wasted_always_s": waste_a, "wasted_gated_s_mean": float(np.mean(wg)),
            "wasted_gated_s_sd": float(np.std(wg)), "error_model": error_model, "run_s": cfg["run"],
            "misread": cfg["misread"], "miss_run": run_miss_rate(cfg["miss"], cfg["misread"]), **stats,
        })
    return rows


def job(args):
    name, source, x, index, logs, reuse, error_model = args
    t0 = time.perf_counter()
    try:
        data = get_log(name, x, index, logs, reuse)
    except (pybullet.error, ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        return name, index, [], f"error:{type(e).__name__}:{e}", time.perf_counter() - t0
    return name, index, analyse(name, source, x, index, data, error_model), "", time.perf_counter() - t0


def error_rates(rows, error_model):
    print(f"\nmeasured detector error rates ({error_model} model, pooled over all ticks, walls, settings, seeds):")
    print(f"{'preset':<9}{'miss target':>12}{'measured':>10}{'false alarm target':>20}{'measured':>10}"
          f"{'passes/flight':>15}{'re-rolls/flight':>17}{'merged gaps/flight':>20}")
    for preset, cfg in PRESETS.items():
        rs = [r for r in rows if r["preset"] == preset and not r["failed"]]
        tot = {k: sum(r[k] for r in rs) for k in STATS}
        n = len(rs) * N_SEEDS
        miss = tot["missed_ticks"] / tot["win_ticks"] if tot["win_ticks"] else math.nan
        fa = tot["false_alarm_ticks"] / tot["off_ticks"] if tot["off_ticks"] else math.nan
        print(f"{preset:<9}{cfg['miss']:>12.2%}{miss:>10.2%}{cfg['false_alarm']:>20.2%}{fa:>10.2%}"
              f"{tot['passes'] / n:>15.1f}{tot['rerolls'] / n:>17.1f}{tot['merged_gaps'] / n:>20.1f}")
    print(f"a pass starts when the footprint reaches a window it has been off for at least {PASS_GAP} s; "
          f"re-rolls are passes after the first on the same window; merged gaps are shorter absences that kept the pass")


def summarize(rows, names):
    by = defaultdict(list)
    for r in rows:
        if not r["failed"]:
            by[(r["setting"], r["preset"])].append(r)
    out = []
    for name in names:
        for preset in PRESETS:
            rs = by[(name, preset)]
            col = lambda k: np.array([r[k] for r in rs], dtype=float)
            out.append({
                "setting": name, "preset": preset, "n": len(rs),
                "saved": float(np.nanmean(col("liquid_saved_pct_mean"))) if rs else math.nan,
                "saved_sd": float(np.nanstd(col("liquid_saved_pct_mean"))) if rs else math.nan,
                "saved_seed_sd": float(np.nanmean(col("liquid_saved_pct_sd"))) if rs else math.nan,
                "lost": float(np.mean(col("coverage_lost_pp_mean"))) if rs else math.nan,
                "lost_sd": float(np.std(col("coverage_lost_pp_mean"))) if rs else math.nan,
                "lost_seed_sd": float(np.mean(col("coverage_lost_pp_sd"))) if rs else math.nan,
                "cov_always": float(np.mean(col("coverage_always"))) if rs else math.nan,
                "cov_gated": float(np.mean(col("coverage_gated_mean"))) if rs else math.nan,
                "waste_always": float(np.mean(col("wasted_always_s"))) if rs else math.nan,
                "waste_gated": float(np.mean(col("wasted_gated_s_mean"))) if rs else math.nan,
                "liq_always": float(np.mean(col("liquid_always_s"))) if rs else math.nan,
            })
    return out


def plot(summary, names, path, error_model):
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
    markers = {"perfect": "o", "good": "s", "poor": "^"}
    fig = Figure(figsize=(7.5, 5.5))
    ax = fig.add_subplot()
    for k, name in enumerate(names):
        c = colors[k % len(colors)]
        for s in summary:
            if s["setting"] != name or not s["n"]:
                continue
            ax.errorbar(s["lost"], s["saved"], xerr=s["lost_sd"], yerr=s["saved_sd"], fmt=markers[s["preset"]],
                        color=c, ms=8, capsize=3, alpha=0.85)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_xlabel("glass coverage lost (percentage points)")
    ax.set_ylabel("liquid saved (%)")
    ax.set_title(f"Spray gating on {VAL_SET} walls, {error_model} detector errors\n"
                 f"mean and SD across walls ({N_SEEDS} detector seeds each)")
    h1 = [Line2D([], [], color=colors[k % len(colors)], marker="o", ls="", label=n) for k, n in enumerate(names)]
    h2 = [Line2D([], [], color="black", marker=m, ls="", label=p) for p, m in markers.items()]
    leg = ax.legend(handles=h1, title="setting", loc="lower right", fontsize=8)
    ax.add_artist(leg)
    ax.legend(handles=h2, title="detector", loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=140, bbox_inches="tight")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Spray gating study: fly settings unchanged on val2 walls, record positions, and "
                    "replay a window detector driving a diverter valve on top of each flight.")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS),
                    help="hand_tuned or method:s<seed>:<cand>, optionally =description")
    ap.add_argument("--walls", type=int, nargs="+", default=list(range(N_WALLS)))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/spray_gating")
    ap.add_argument("--reuse-logs", action="store_true", help="replay saved position logs instead of flying")
    ap.add_argument("--error-model", choices=ERROR_MODELS, default="correlated",
                    help="correlated: misses and false alarms come in runs plus whole-window misreads; "
                         "independent: every tick drawn on its own (writes <out>_independent)")
    a = ap.parse_args(argv)
    results = Path(a.results)
    base = Path(a.out)
    logs = base.parent / f"{base.name}_logs"
    out = base if a.error_model == "correlated" else base.with_name(f"{base.name}_{a.error_model}")
    settings = [resolve(s, results) for s in a.settings]
    names = [n for n, _, _ in settings]
    jobs = [(n, src, x, i, logs, a.reuse_logs, a.error_model) for n, x, src in settings for i in a.walls]
    print(f"{len(jobs)} {VAL_SET} flights ({len(settings)} settings x {len(a.walls)} walls), "
          f"{len(PRESETS)} presets x {N_SEEDS} detector seeds each, {a.error_model} detector errors", flush=True)
    rows, errors = [], []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(a.workers, initializer=_quiet) as pool:
        futures = [pool.submit(job, j) for j in jobs]
        for k, fut in enumerate(as_completed(futures), 1):
            name, index, r, err, _ = fut.result()
            rows += r
            if err:
                errors.append((name, index, err))
            if k % 25 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} flights, {time.perf_counter() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: (names.index(r["setting"]), r["wall"], list(PRESETS).index(r["preset"])))
    for name, index, err in errors:
        print(f"simulator error, flight skipped: {name} wall {index}: {err}")
    bad = sorted({(r["setting"], r["wall"]) for r in rows if not r["replay_ok"]})
    if bad:
        sys.exit(f"replay check failed on {len(bad)} flights: {bad[:10]}")
    n_flights = len({(r['setting'], r['wall']) for r in rows})
    print(f"replay check: always-on replay matches the scorer's cleaned cells exactly on {n_flights}/{n_flights} flights")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    for name in names:
        failed = sorted({r["wall"] for r in rows if r["setting"] == name and r["failed"]})
        err = [i for n, i, _ in errors if n == name]
        print(f"{name}: {len(failed)} failed flights excluded from means {failed or ''}"
              f"{f', {len(err)} simulator errors {err}' if err else ''}")
    summary = summarize(rows, names)
    print()
    print(f"{'setting':<16}{'preset':<9}{'walls':>6}{'liquid saved %':>20}{'coverage lost pp':>20}"
          f"{'cov always':>11}{'cov gated':>10}{'waste s always':>15}{'gated':>7}")
    for s in summary:
        print(f"{s['setting']:<16}{s['preset']:<9}{s['n']:>6}"
              f"{s['saved']:>9.1f} ± {s['saved_sd']:<4.1f}({s['saved_seed_sd']:.1f})"
              f"{s['lost']:>9.2f} ± {s['lost_sd']:<4.2f}({s['lost_seed_sd']:.2f})"
              f"{s['cov_always']:>11.1%}{s['cov_gated']:>10.1%}{s['waste_always']:>15.1f}{s['waste_gated']:>7.1f}")
    print("± is SD across walls of each wall's 5-seed mean; (x) is the mean SD across the 5 detector seeds")
    error_rates(rows, a.error_model)
    plot(summary, names, out.with_suffix(".png"), a.error_model)
    print(f"\nwrote {out.with_suffix('.csv')}, {out.with_suffix('.png')}, logs in {logs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
