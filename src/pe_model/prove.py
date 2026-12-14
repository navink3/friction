"""Prove the code on synthetic data.

One command runs every recovery check, the validation metrics, the frozen selection rules
and the ablations on a synthetic dataset whose truth is known, and writes
reports/synthetic_recovery.md. Thresholds come from config/thresholds.yaml and are reported
as met or missed; none is moved here.

This module reads planted truth and may import the generator: it is the proof harness, not
model code, and is exempt from that test like the CLI.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.backtest import B0, B1, B2, walk_forward
from pe_model.backtest.interface import FundValuer
from pe_model.backtest.metrics import (
    leakage_by_horizon,
    leakage_features,
    leakage_test,
    realised_leakage,
    stress_label,
    summary,
    with_errors,
)
from pe_model.backtest.ml_rules import beats_on, network_kept
from pe_model.calibration.conformal import conformalize, coverage
from pe_model.engine.replay import Engine
from pe_model.layer1 import unsmooth as U
from pe_model.layer1.corrected import CorrectedLayer1
from pe_model.layer1.midas import MidasNowcast
from pe_model.layer1.model import Layer1, ParticleIndexFilter
from pe_model.layer1.returns import reported_returns
from pe_model.layer2.features import STRATEGIES
from pe_model.layer2.labels import listed_labels, trade_labels
from pe_model.layer2.model import Layer2
from pe_model.layer2.pacing import fit_pacing
from pe_model.layer2.pricer import quote
from pe_model.layer2.required_return import Hierarchical, Ridge
from pe_model.layer2.solver import implied_return
from pe_model.store import PointInTimeStore
from pe_model.synth.generate import SynthData, generate_profile
from pe_model.synth.valuation import project_flows


def _log(path: Path, msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with path.open("a") as f:
        f.write(line + "\n")


def truth_events(d: SynthData) -> pd.DataFrame:
    q = d.truth["fund_quarterly"].merge(
        d.truth["funds"][["fund_id", "commitments", "tier", "strategy"]]
    )
    nav = d.tables["fund_nav"][["fund_id", "as_of", "known_at"]]
    q = q.merge(nav, on=["fund_id", "as_of"], how="left")
    return pd.DataFrame(
        {
            "fund_id": q.fund_id,
            "as_of": q.as_of,
            "truth": q.true_lp_net,
            "commitments": q.commitments,
            "tier": q.tier,
            "strategy": q.strategy,
            "truth_known_at": q.known_at.fillna(q.as_of + pd.Timedelta(days=90)),
        }
    )


def unsmoothing_check(d: SynthData, store: PointInTimeStore) -> dict[str, float]:
    snap = store.as_known("2200-01-01 00:00+00:00")
    rr = reported_returns(snap)
    strategy = d.tables["funds"].set_index("fund_id")["strategy"]
    panel = U.unsmooth_panel(rr, U.fit_by_strategy(rr, strategy), strategy)
    q = d.truth["fund_quarterly"].sort_values(["fund_id", "day"]).copy()
    flow = q.groupby("fund_id").cum_calls.diff() - q.groupby("fund_id").cum_lp_dist.diff()
    q["true_ret"] = (q.true_lp_net - flow) / q.groupby("fund_id").true_lp_net.shift() - 1
    p = panel.merge(q[["fund_id", "as_of", "true_ret"]], on=["fund_id", "as_of"]).dropna()
    sd = p.groupby("fund_id")[["true_ret", "ret", "ret_unsmoothed"]].std().median()
    return {
        "true": float(sd["true_ret"]),
        "reported": float(sd["ret"]),
        "unsmoothed": float(sd["ret_unsmoothed"]),
        "rel_error": float(abs(sd["ret_unsmoothed"] / sd["true_ret"] - 1)),
    }


def solver_check(d: SynthData) -> float:
    t = d.truth["trades"]
    t = t[t.trade_id.notna()]
    errs = []
    for r in t.to_dict("records"):
        dist, calls = project_flows(
            float(r["true_fv"]),
            float(r["unfunded"]),
            float(r["years_left"]),
            float(r["years_to_ip_end"]),
            float(r["growth"]),
        )
        errs.append(implied_return(dist, calls, float(r["price"])) - float(r["r_star"]))
    return float(np.nanmax(np.abs(errs)))


def score(store: PointInTimeStore, pred: pd.DataFrame, market_vol: pd.Series) -> dict[str, Any]:
    s = leakage_features(store, with_errors(pred))
    s["period"] = stress_label(s["as_of"])
    s["mkt_vol"] = market_vol.reindex(
        s.as_of.dt.tz_convert(None).dt.normalize(), method="ffill"
    ).to_numpy()
    s["group"] = s["strategy"].astype(str) + "|" + s["tier"].astype(str)
    out: dict[str, Any] = {
        "summary": summary(s),
        "leakage": leakage_test(s),
        "horizons": leakage_by_horizon(s),
        "realised": realised_leakage(s),
        "scored": s,
    }
    if {"p10", "p90"} <= set(s.columns):
        cal = conformalize(s, group="group", scale="mkt_vol")
        warm = cal[cal["p10_c"].notna()]
        out["coverage_raw"] = coverage(warm, "p10", "p90")
        out["coverage"] = coverage(warm, "p10_c", "p90_c")
        out["coverage_by"] = {
            col: {str(k): coverage(g, "p10_c", "p90_c") for k, g in warm.groupby(col)}
            for col in ("strategy", "tier", "period")
        }
    return out


def uncorrected(pred: pd.DataFrame) -> pd.DataFrame:
    """The plain filter's predictions, carried by the corrected model's `*_base` columns."""
    base = [c for c in pred.columns if c.endswith("_base")]
    out = pred.drop(columns=[c.removesuffix("_base") for c in base] + ["correction"])
    out = out.rename(columns={c: c.removesuffix("_base") for c in base})
    out["model"] = "layer1"
    return out


def engine_check(store: PointInTimeStore, labels: pd.DataFrame, at: pd.Timestamp) -> dict[str, Any]:
    """Replay two moments a minute apart with nothing private in between."""
    eng = Engine(store, labels)
    t = at + pd.Timedelta(days=3)
    a = {r.stake_id: r for r in eng.revalue(t)}
    b = {r.stake_id: r for r in eng.revalue(t + pd.Timedelta(minutes=1))}
    again = {r.stake_id: r for r in eng.revalue(t + pd.Timedelta(minutes=1))}
    gaps = [
        abs(sum(r.attribution.components.values()) - (r.fv_point - r.attribution.fv_previous))
        / max(abs(r.fv_point), 1.0)
        for r in a.values()
    ]
    moves = [abs(b[k].fv_point / r.fv_point - 1) for k, r in a.items() if k in b and r.fv_point]
    status: dict[str, int] = {}
    for r in a.values():
        status[str(r.status)] = status.get(str(r.status), 0) + 1
    return {
        "at": str(t),
        "records": len(a),
        "paths": [p for _, p in eng.path],
        "max_attribution_gap": float(max(gaps)) if gaps else float("nan"),
        "max_move_one_minute": float(max(moves)) if moves else float("nan"),
        "repeat_identical": all(again[k].fv_point == r.fv_point for k, r in b.items()),
        "wound_up": eng.wound_up,
        "tier3_tradeable": sum(
            1 for r in a.values() if int(r.data_tier) == 3 and str(r.status) == "tradeable"
        ),
        "status": status,
    }


def run(profile: str, seed: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / f"prove-{profile}-seed{seed}.log"
    log.write_text("")
    thr = config.load("thresholds")
    _log(log, f"generating {profile} seed {seed}")
    d = generate_profile(profile, seed)
    store = PointInTimeStore(d.tables)
    mk = d.truth["markets"].set_index("date")["r_mkt"]
    market_vol = mk.rolling(63).std() * np.sqrt(252)
    res: dict[str, Any] = {"profile": profile, "seed": seed}

    _log(log, "unsmoothing and solver recovery")
    res["unsmoothing"] = unsmoothing_check(d, store)
    res["solver_max_abs_error"] = solver_check(d)

    events = truth_events(d)
    events12 = events[events.tier <= 2]
    preds: dict[str, pd.DataFrame] = {}
    corrected = CorrectedLayer1()  # also returns the uncorrected filter (`*_base` columns)
    models: list[FundValuer] = [
        B0(),
        B1(),
        B2(),
        MidasNowcast(),
        corrected,
        ParticleIndexFilter(),
        Layer1(use_bottom_up=False),
    ]
    models[-1].name = "ablation-no-holdings"
    for m in models:
        _log(log, f"walk-forward {m.name}")
        ev = events if m.name.startswith("layer1") else events12
        preds[m.name] = walk_forward(m, store, ev, allow_test=True)
        if m is corrected:
            preds["layer1"] = uncorrected(preds[m.name])
            preds["layer1"].to_parquet(out_dir / f"pred-{profile}-layer1.parquet")
        preds[m.name].to_parquet(out_dir / f"pred-{profile}-{m.name}.parquet")
    res["correction_fits"] = corrected.history
    scores = {name: score(store, p, market_vol) for name, p in preds.items()}
    res["section11"] = {
        k: {
            "summary": v["summary"],
            "leakage_joint_p": v["leakage"]["joint_p"],
            "horizons": {h: r["joint_p"] for h, r in v["horizons"].items()},
            "realised_bps": v["realised"]["L_bps"],
            "coverage_raw": v.get("coverage_raw"),
            "coverage": v.get("coverage"),
            "coverage_by": v.get("coverage_by"),
        }
        for k, v in scores.items()
    }

    # Like-for-like accuracy on Tier 1-2 events every model valued.
    keys: set[tuple[Any, Any]] = set()
    for i, name in enumerate(("B2", "midas", "layer1")):
        s = scores[name]["scored"]
        k = set(zip(s.fund_id, s.as_of, strict=True))
        keys = k if i == 0 else keys & k
    common = {}
    for name, v in scores.items():
        s = v["scored"]
        s = s[[(a, b) in keys for a, b in zip(s.fund_id, s.as_of, strict=True)]]
        common[name] = {
            "n": len(s),
            "mae": float(s.abs_err.mean()),
            "by_strategy": s.groupby("strategy").abs_err.mean().to_dict(),
        }
    res["common"] = common
    res["filter_vs_b2"] = common["layer1"]["mae"] / common["B2"]["mae"]

    _log(log, "selection rules on validation data")
    res["selection"] = beats_on(scores, "validation")
    res["correction_kept"] = network_kept(scores, "layer1-corrected", "layer1", "validation")

    _log(log, "layer 2 labels (Layer 1 fair value) and required-return models")
    labels = trade_labels(store, Layer1())
    labels.to_parquet(out_dir / f"labels-{profile}.parquet")
    labels = labels.sort_values("as_of")
    cut = int(len(labels) * 0.7)
    tr, te = labels.iloc[:cut], labels.iloc[cut:]
    y = te["implied_return"].to_numpy()
    snap_tr = store.as_known(pd.Timestamp(tr.as_of.max()))
    defaults = config.load("layer2")["pacing"]["defaults"]
    growth = {s: float(fit_pacing(snap_tr, s, defaults).growth) for s in STRATEGIES}
    lis = listed_labels(store, growth, config.load("layer2")["listed"]["duration_years"])
    lis_tr = lis[lis.as_of <= tr.as_of.max()] if len(lis) else lis
    rr: dict[str, Any] = {
        "n_train": len(tr),
        "n_test": len(te),
        "naive_mae": float(np.abs(y - tr.implied_return.mean()).mean()),
    }
    rr["ridge_mae"] = float(np.abs(Ridge().fit(tr).predict(te)[0] - y).mean())
    h = Hierarchical().fit(tr)
    hm, hs = h.predict(te)
    rr["hierarchical_mae"] = float(np.abs(hm - y).mean())
    rr["hierarchical_pooled_mae"] = (
        float(np.abs(Hierarchical().fit(tr, listed=lis_tr).predict(te)[0] - y).mean())
        if len(lis_tr)
        else None
    )
    # Price accuracy and band coverage on held-out trades.
    l2 = Layer2(min_trades_per_strategy=0).fit(store.as_known(pd.Timestamp(tr.as_of.max())), tr)
    rows = []
    for (_, t), m, s in zip(te.iterrows(), hm, hs, strict=True):
        pace = l2.pacing[t.strategy]
        fv = {
            "point": t.fv,
            "p10": t.fv * np.exp(-1.2816 * max(t.fv_log_sd, 0.01)),
            "p90": t.fv * np.exp(1.2816 * max(t.fv_log_sd, 0.01)),
        }
        q = quote(pace, fv, t.unfunded, float(t.age or 0.0), float(m), float(s))
        rows.append(
            {**q, "truth": t.price, "as_of": t.as_of, "truth_known_at": pd.Timestamp(t.known_at)}
        )
    pq = pd.DataFrame(rows)
    rr["price_mae_pct"] = float((pq.price_mid / pq.truth - 1).abs().mean())
    rr["coverage80_raw"] = coverage(pq, "price_p10", "price_p90")
    rr["coverage50_raw"] = coverage(pq, "price_bid", "price_ask")
    # The frozen selection rule (Layer2._select) on the trades known at the split.
    chosen = Layer2().fit(snap_tr, tr, lis_tr if len(lis_tr) else None)
    rr["selection"] = chosen.selection_log
    rr["use_learned"] = sorted(chosen.use_learned)
    rr["learned_model"] = chosen.learned_name
    res["layer2"] = rr

    _log(log, "event engine: records, fast path and no jump without news")
    res["engine"] = engine_check(store, labels, pd.Timestamp(events.as_of.max()))

    _log(log, "writing report")
    (out_dir / f"synthetic_recovery-{profile}-seed{seed}.json").write_text(
        json.dumps(res, indent=2, default=str)
    )
    name = "synthetic_recovery.md" if profile == "large" else f"synthetic_recovery-{profile}.md"
    path = Path("reports") / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(render(res, thr))
    _log(log, f"done: {path}")
    return path


def _pct(x: Any) -> str:
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{100 * x:.1f}%"


def _fmt4(x: Any) -> str:
    return "–" if x is None else f"{x:.4f}"


def _ok(flag: bool) -> str:
    return "met" if flag else "**missed**"


def _fmt_any(v: Any) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def render(res: dict[str, Any], thr: dict[str, Any]) -> str:
    syn, l1 = thr["synthetic"], thr["layer1"]
    s11 = res["section11"]
    lo, hi = l1["coverage_80"]
    cov = s11["layer1"]["coverage"]
    eng = res["engine"]
    lines = [
        f"# Synthetic recovery report ({res['profile']} profile, seed {res['seed']})",
        "",
        "Truth is planted, so each part can be "
        "checked. Thresholds are those fixed in `config/thresholds.yaml` before this run.",
        "",
        "## Recovery checks",
        "",
        "| Check | Result | Threshold | Status |",
        "|---|---|---|---|",
        "| Unsmoothing recovers true volatility | "
        f"{_pct(res['unsmoothing']['unsmoothed'])} against "
        f"{_pct(res['unsmoothing']['true'])} (reported {_pct(res['unsmoothing']['reported'])}) | "
        f"within {_pct(syn['unsmoothing_vol_recovery_rel'])} | "
        f"{_ok(res['unsmoothing']['rel_error'] <= syn['unsmoothing_vol_recovery_rel'])} |",
        f"| Solver recovers the planted required return | max error "
        f"{res['solver_max_abs_error']:.2e} | {syn['solver_required_return_abs']} | "
        f"{_ok(res['solver_max_abs_error'] <= syn['solver_required_return_abs'])} |",
        f"| Filter tracks true value: MAE / B2 MAE (common events) | {res['filter_vs_b2']:.2f} | "
        f"≤ {syn['filter_tracking_mae_vs_b2_max_ratio']} | "
        f"{_ok(res['filter_vs_b2'] <= syn['filter_tracking_mae_vs_b2_max_ratio'])} |",
        f"| Learned required return, out-of-sample MAE | {res['layer2']['hierarchical_mae']:.4f} | "
        f"≤ {syn['learned_required_return_mae_max']} | "
        f"{_ok(res['layer2']['hierarchical_mae'] <= syn['learned_required_return_mae_max'])} |",
        f"| Layer 1 80% band coverage after conformal | {_pct(cov)} (raw "
        f"{_pct(s11['layer1']['coverage_raw'])}) | {_pct(lo)}-{_pct(hi)} | "
        f"{_ok(cov is not None and lo <= cov <= hi)} |",
        "| Leakage test fires on a stale price (B0) | "
        f"joint p = {s11['B0']['leakage_joint_p']:.2g} | "
        f"< 0.05 | {_ok(s11['B0']['leakage_joint_p'] < 0.05)} |",
        f"| Leakage test quiet on Layer 1 | joint p = {s11['layer1']['leakage_joint_p']:.2g} | "
        f"≥ {l1['leakage_p_min']} | "
        f"{_ok(s11['layer1']['leakage_joint_p'] >= l1['leakage_p_min'])} |",
        "| Leakage test quiet with the correction network on | joint p = "
        f"{s11['layer1-corrected']['leakage_joint_p']:.2g} | ≥ {l1['leakage_p_min']} | "
        f"{_ok(s11['layer1-corrected']['leakage_joint_p'] >= l1['leakage_p_min'])} |",
        f"| Engine: attribution adds up to the change in fair value | max gap "
        f"{eng['max_attribution_gap']:.1e} of value | ≤ 1e-6 | "
        f"{_ok(eng['max_attribution_gap'] <= 1e-6)} |",
        f"| Engine: no jump without new information (one minute, {eng['paths'][-2]} path) | "
        f"max move {eng['max_move_one_minute']:.1e} | < 1e-4 | "
        f"{_ok(eng['max_move_one_minute'] < 1e-4 and eng['paths'][-2] == 'fast')} |",
        f"| Engine: same moment, same answer | {eng['repeat_identical']} | identical | "
        f"{_ok(eng['repeat_identical'])} |",
        f"| Engine: Tier 3 stakes never tradeable | {eng['tier3_tradeable']} tradeable | 0 | "
        f"{_ok(eng['tier3_tradeable'] == 0)} |",
        "",
        "## Metrics (synthetic truth; all segments, test window included)",
        "",
        "| Model | Events | MAE | Mean signed | Signed p | Coverage 80 (calibrated) | "
        "Leakage p (daily / weekly / quarterly) | Realised leakage (bps) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in s11.items():
        sm, hz = r["summary"], r["horizons"]
        lines.append(
            f"| {name} | {int(sm['n'])} | {_pct(sm.get('mae'))} | {_pct(sm.get('mean_signed'))} | "
            f"{sm.get('signed_p', float('nan')):.2g} | {_pct(r.get('coverage'))} | "
            f"{hz['daily']:.2g} / {hz['weekly']:.2g} / {hz['quarterly']:.2g} | "
            f"{r['realised_bps']:.0f} |"
        )
    lines += [
        "",
        "## Like-for-like accuracy (Tier 1-2 events every model valued)",
        "",
        "| Model | Events | MAE | " + " | ".join(sorted(res["common"]["B2"]["by_strategy"])) + " |",
        "|---|---|---|" + "---|" * len(res["common"]["B2"]["by_strategy"]),
    ]
    for name, c in res["common"].items():
        lines.append(
            f"| {name} | {c['n']} | {_pct(c['mae'])} | "
            + " | ".join(
                _pct(c["by_strategy"].get(s)) for s in sorted(res["common"]["B2"]["by_strategy"])
            )
            + " |"
        )
    lines += ["", "## Coverage of Layer 1's calibrated band by group", ""]
    for col, vals in (s11["layer1"]["coverage_by"] or {}).items():
        lines.append(f"- {col}: " + ", ".join(f"{k} {_pct(v)}" for k, v in vals.items()))
    rr = res["layer2"]
    lines += [
        "",
        "## Layer 2",
        "",
        f"Trades: {rr['n_train']} for training, {rr['n_test']} held out (later in time).",
        "",
        "| Model | Out-of-sample MAE of the required return |",
        "|---|---|",
        f"| Naive mean | {rr['naive_mae']:.4f} |",
        f"| Ridge | {rr['ridge_mae']:.4f} |",
        f"| Hierarchical | {rr['hierarchical_mae']:.4f} |",
        f"| Hierarchical pooled with listed vehicles | {_fmt4(rr['hierarchical_pooled_mae'])} |",
        "",
        f"Price: mean absolute error of the mid against trade prices "
        f"{_pct(rr['price_mae_pct'])}; before conformal calibration the 80% band covers "
        f"{_pct(rr['coverage80_raw'])} and bid-ask covers {_pct(rr['coverage50_raw'])} "
        "(target 50%).",
        "",
        (
            f"Selection rule on the {rr['selection']['n_train']} training trades (validated "
            f"on the latest {rr['selection']['n_validation']}): learned model "
            f"**{rr['learned_model'] or 'none'}**, used for "
            f"{', '.join(rr['use_learned']) or 'no strategy'}; every other strategy uses the "
            "fallback."
            if rr["selection"]
            else "Selection rule: no strategy has the trades the learned model needs "
            "(`layer2_learned_min_trades_per_strategy`), so every stake uses the fallback."
        ),
        "",
        *[
            f"- {k}: {_fmt_any(v)}"
            for k, v in rr["selection"].items()
            if k not in ("n_train", "n_validation")
        ],
        "",
        "## Selection by the frozen rules (validation segment)",
        "",
    ]
    for rule, decision in res["selection"].items():
        lines.append(f"- {rule}: {decision}")
    ck = res["correction_kept"]
    trained = [h for h in res["correction_fits"] if h["trained"]]
    first = str(trained[0]["at"])[:10] if trained else "never"
    lines += [
        f"- layer1-corrected vs layer1 / all strategies (n={ck['n']}): "
        f"{'layer1-corrected' if ck['kept'] else 'layer1'} (beats: {ck['beats']}, "
        f"leakage p = {ck['leakage_p']:.2g})",
        "",
        "## Correction network (D-07)",
        "",
        f"Trained at {len(trained)} of {len(res['correction_fits'])} scheduled refits; first "
        f"trained at {first} (cut-offs: training pairs and exits in "
        "`config/cutoffs.yaml`). On synthetic data a gain shows only what the simulator "
        "plants; the rule above decides on real data.",
        "",
        f"Engine replay at {eng['at'][:16]}: {eng['records']} records, statuses "
        + ", ".join(f"{k} {v}" for k, v in sorted(eng["status"].items()))
        + f"; {len(eng['wound_up'])} funds treated as wound up and not quoted (A-13).",
    ]
    lines += [
        "",
        "## Ablations (like-for-like MAE)",
        "",
        "- Without holdings (top-down filter only): "
        f"{_pct(res['common']['ablation-no-holdings']['mae'])} "
        f"against {_pct(res['common']['layer1']['mae'])} with them.",
        f"- Particle filter where configured: {_pct(res['common']['layer1-particle']['mae'])}.",
        "- With the correction network: "
        f"{_pct(res['common']['layer1-corrected']['mae'])} "
        f"against {_pct(res['common']['layer1']['mae'])} without it.",
        "",
        "Findings behind these numbers are in `logs/findings.md`.",
    ]
    return "\n".join(lines) + "\n"
