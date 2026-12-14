"""`pe-model scorecard`: the prospective record and its scorecard.

Every value the model emitted before a truth arrived is a test nobody could have tuned on
(docs/guides/evaluation-rubric.md, Use 2). This module matches kept valuation records to
the fund NAVs and stake trades that arrived later, and scores the matched pairs with the
functions the final report uses, so a score here means what it means at acceptance.

Any other valuer is scored on the same events (Use 3): an earlier version of the model,
whose records are kept beside the current one's, or an outside model whose answers are
supplied as a file. Nothing here fits anything, changes a record or connects to a network.

How a record meets a truth:

- A record is a stake's value at `valued_at`. It becomes a fund value (LP net value, fund
  currency) by dividing by the stake's share and exchange rate as they stood at that
  moment, which are the ones the engine multiplied by.
- A reported NAV dated D, first known at K, is scored against the value standing at D: the
  last one valued on or before D, at most `matching.max_gap_days` earlier, and before K.
- The error is taken at the moment of the value. Public information for the leakage test,
  the baselines and the stress label are all read as known at that moment.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy import stats

from pe_model import config
from pe_model.backtest.baselines import B0, B2
from pe_model.backtest.interface import POINT, FundValuer
from pe_model.backtest.metrics import with_errors
from pe_model.evaluate.stat_tests import kupiec
from pe_model.intake.dataset import data_hash, read_tables
from pe_model.layer1.stake import VALUE_COLUMNS, stake_values
from pe_model.layer2.labels import cash_price
from pe_model.ml.ladder import beats
from pe_model.run.final import _metrics
from pe_model.run.report import LABELS, _f, acceptance_table
from pe_model.run.scoring import market_vol
from pe_model.run.truths import (
    END_OF_TIME,
    add_unsmoothed,
    nav_truth_events,
    selection_truth,
    with_truth,
)
from pe_model.store import PointInTimeStore

RECORD_FIELDS = [
    "stake_id",
    "fund_id",
    "valued_at",
    "model_version",
    "spec_hash",
    "fv_point",
    "fv_p10",
    "fv_p90",
    "price_bid",
    "price_mid",
    "price_ask",
    "data_tier",
    "status",
]
ANSWER_FIELDS = ["stake_id", "valued_at", "fv_point", "model_version"]
BAND = ["p10", "p90"]
WINDOWS = {"recent": "last {n} quarters", "all": "since the first record"}


class ScorecardRefused(RuntimeError):
    pass


def _cfg() -> dict[str, Any]:
    cfg: dict[str, Any] = config.load("monitor")
    return cfg


# ------------------------------------------------------------------- reading


def load_records(folder: Path) -> pd.DataFrame:
    """Every kept valuation record under `folder`: the `.jsonl` files `pe-model value`
    writes. A stake valued twice at one moment by one version keeps its last record."""
    rows: list[dict[str, Any]] = []
    for path in sorted(folder.rglob("*.jsonl")):
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if "stake_id" in rec:  # the first line of each file describes the run
                rows.append({k: rec.get(k) for k in RECORD_FIELDS})
    df = pd.DataFrame(rows, columns=RECORD_FIELDS)
    df["valued_at"] = pd.to_datetime(df["valued_at"], utc=True).astype("datetime64[ns, UTC]")
    df["valuer"] = df["model_version"].astype(str)
    return df.drop_duplicates(["valuer", "stake_id", "valued_at"], keep="last")


def load_answers(name: str, path: Path) -> pd.DataFrame:
    """An outside valuer's answers: a CSV with `stake_id`, `valued_at` (with its time zone),
    `fv_point`, `model_version` and, if it gives a band, `fv_p10` and `fv_p90`. A request it
    refused or answered out of form stays in the file with the value left empty: it counts
    against the valuer and is never dropped (K4). Each version is a valuer of its own (K2)."""
    df = pd.read_csv(path, dtype={"stake_id": str, "model_version": str})
    missing = [c for c in ANSWER_FIELDS if c not in df.columns]
    if missing:
        raise ScorecardRefused(f"{path}: no column {', '.join(missing)}")
    if df["model_version"].isna().any() or (df["model_version"].str.strip() == "").any():
        raise ScorecardRefused(f"{path}: every answer must name the exact model and version")
    stamps = [pd.Timestamp(v) for v in df["valued_at"]]
    if any(s.tzinfo is None for s in stamps):
        raise ScorecardRefused(f"{path}: `valued_at` needs a time zone on every row")
    df["valued_at"] = pd.DatetimeIndex([s.tz_convert("UTC") for s in stamps]).astype(
        "datetime64[ns, UTC]"
    )
    for c in ("fv_point", "fv_p10", "fv_p90"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    df["valuer"] = name + ": " + df["model_version"].str.strip()
    out = df.drop_duplicates(["valuer", "stake_id", "valued_at"], keep="last")
    return out.reindex(columns=[*RECORD_FIELDS, "valuer"])


def in_form(answers: pd.DataFrame) -> pd.Series:
    """True where an answer is a value, with an ordered band if the valuer gives bands."""
    point = answers["fv_point"]
    ok = point.notna() & np.isfinite(point.astype(float)) & (point > 0)
    if answers[["fv_p10", "fv_p90"]].notna().any().any():
        ok &= (answers["fv_p10"] <= point) & (point <= answers["fv_p90"])
    return pd.Series(ok, index=answers.index)


# ------------------------------------------------------------ records to funds


def stake_factors(store: PointInTimeStore, answers: pd.DataFrame) -> pd.DataFrame:
    """For every answer, the fund, share and exchange rate standing at its moment."""
    parts = []
    for at, g in answers.groupby("valued_at"):
        snap = store.as_known(pd.Timestamp(cast(Any, at)))
        fund_ids = snap.latest("funds")["fund_id"].astype(str)
        ones = pd.DataFrame(1.0, index=pd.Index(fund_ids, name="fund_id"), columns=VALUE_COLUMNS)
        sv = stake_values(snap, ones, sorted(g["stake_id"].unique()))
        cols = {"fund_id": "fund", "share": "share", "fx": "fx"}
        parts.append(g[["stake_id"]].join(sv[list(cols)].rename(columns=cols), on="stake_id"))
    if not parts:
        return pd.DataFrame(columns=["stake_id", "fund", "share", "fx"], index=answers.index)
    return pd.concat(parts).reindex(answers.index)


def fund_level(store: PointInTimeStore, answers: pd.DataFrame) -> pd.DataFrame:
    """One row per valuer, fund and moment: the stakes' values over share and exchange rate
    (the median, where a valuer priced several stakes of one fund)."""
    f = stake_factors(store, answers)
    factor = (f["share"].astype(float) * f["fx"].astype(float)).where(lambda x: x > 0)
    est = pd.DataFrame(
        {
            "valuer": answers["valuer"],
            "fund_id": f["fund"],
            "valued_at": answers["valued_at"],
            POINT: answers["fv_point"].astype(float) / factor,
            "p10": answers["fv_p10"].astype(float) / factor,
            "p90": answers["fv_p90"].astype(float) / factor,
            "tier": pd.to_numeric(answers["data_tier"], errors="coerce"),
        }
    ).dropna(subset=["fund_id", POINT])
    keys = ["valuer", "fund_id", "valued_at"]
    out = est.groupby(keys, as_index=False).median(numeric_only=True)
    out["tier"] = out["tier"].round().astype("Int64")
    return out


# ------------------------------------------------------------------ matching


def match(est: pd.DataFrame, events: pd.DataFrame, max_gap_days: float) -> pd.DataFrame:
    """Each truth with the value of each valuer that stood at its date. `as_of` becomes the
    moment of the value; the truth's own date is kept as `truth_as_of`."""
    left = events.sort_values("as_of").assign(fund_id=lambda d: d["fund_id"].astype(str))
    left["as_of"] = left["as_of"].astype("datetime64[ns, UTC]")
    parts = []
    for _, one in est.groupby("valuer"):
        right = one.sort_values("valued_at").assign(fund_id=lambda d: d["fund_id"].astype(str))
        m = pd.merge_asof(
            left,
            right,
            left_on="as_of",
            right_on="valued_at",
            by="fund_id",
            direction="backward",
            tolerance=pd.Timedelta(days=max_gap_days),
        )
        parts.append(m[m["valued_at"].notna() & (m["valued_at"] < m["truth_known_at"])])
    if not parts:
        parts = [left.iloc[:0].reindex(columns=[*left.columns, *est.columns.drop("fund_id")])]
    m = pd.concat(parts).rename(columns={"as_of": "truth_as_of"})
    return m.assign(as_of=m["valued_at"]).reset_index(drop=True)


def baseline(store: PointInTimeStore, matched: pd.DataFrame, model: FundValuer) -> pd.DataFrame:
    """A baseline's value for the same funds at the same moments, from what was known then."""
    parts = []
    for at, g in matched.groupby("as_of"):
        snap = store.as_known(pd.Timestamp(cast(Any, at)))
        v = model.value(snap, sorted(g["fund_id"].unique()))
        parts.append(g.assign(**{POINT: g["fund_id"].map(v[POINT]).astype(float)}))
    out = pd.concat(parts) if parts else matched.copy()
    return out.drop(columns=[c for c in (*BAND, "tier") if c in out.columns])


def recent(matched: pd.DataFrame, quarters: int) -> pd.DataFrame:
    """The matched pairs whose truths fall in the last `quarters` quarters with a truth."""
    if matched.empty:
        return matched
    q = pd.PeriodIndex(matched["truth_as_of"].dt.tz_convert(None), freq="Q")
    return matched[np.asarray(q > q.max() - quarters)]


# ------------------------------------------------------------------- scoring


def _score(store: PointInTimeStore, frame: pd.DataFrame, vol: pd.Series) -> dict[str, Any]:
    """The final report's metrics; an empty frame scores as no events."""
    if not len(with_errors(frame)):
        return {"n": 0.0, "n_dates": 0}
    m = _metrics(store, frame, vol)
    m.setdefault("coverage", float("nan"))
    return m


def _errors(frame: pd.DataFrame) -> pd.Series:
    e = with_errors(frame)
    return pd.Series(
        e["rel_err"].to_numpy(), index=pd.MultiIndex.from_frame(e[["fund_id", "as_of"]])
    )


def triggers(
    recent_m: dict[str, Any],
    all_m: dict[str, Any],
    model_recent: pd.DataFrame,
    b2_recent: pd.DataFrame,
) -> list[dict[str, Any]]:
    """The review levels of the rubric that can be read from the matched pairs. Each is
    raised, clear or not testable; none changes a record or a status."""
    cfg, thr = _cfg(), config.load("thresholds")["layer1"]
    p_below = float(cfg["triggers"]["p_below"])
    need = int(config.load("cutoffs")["reporting"]["leakage_min_dates"])
    dates = int(all_m.get("n_dates", 0))
    few = f"not testable: {dates} valuation dates, needs {need}"
    out: list[dict[str, Any]] = []

    def add(name: str, state: str, detail: str) -> None:
        out.append({"trigger": name, "state": state, "detail": detail})

    ps = {"all horizons": all_m.get("leakage_p"), **(all_m.get("horizons") or {})}
    finite = {k: float(v) for k, v in ps.items() if v is not None and np.isfinite(float(v))}
    if not finite:
        add("Predictable error", few, "leakage test, since the first record")
    else:
        hit = {k: v for k, v in finite.items() if v < p_below}
        detail = ", ".join(f"{k} p = {v:.3f}" for k, v in finite.items())
        add("Predictable error", "raised" if hit else "clear", detail)

    lo, hi = thr["coverage_80"]
    cov = recent_m.get("coverage", float("nan"))
    if not len(model_recent) or not np.isfinite(cov):
        add("Bands drifting", "not testable: no matched pairs with a band", "")
    else:
        e = with_errors(model_recent)
        k = kupiec(((e["truth"] < e["p10"]) | (e["truth"] > e["p90"])).astype(float), 0.20)
        raised = not (lo <= cov <= hi) and k["p"] < p_below
        add(
            "Bands drifting",
            "raised" if raised else "clear",
            f"coverage {cov:.1%} on {k['n']} events, Kupiec p = {k['p']:.3f}",
        )

    sp = all_m.get("signed_p")
    if sp is None or not np.isfinite(float(sp)) or dates < int(cfg["triggers"]["bias_min_dates"]):
        add("Bias", few, "mean signed error, since the first record")
    else:
        add(
            "Bias",
            "raised" if float(sp) < p_below else "clear",
            f"mean signed error {all_m['mean_signed']:+.2%}, p = {float(sp):.3f}",
        )

    both = pd.concat([_errors(model_recent), _errors(b2_recent)], axis=1, keys=["model", "b2"])
    both = both.dropna()
    if len(both) < 10:
        add("Accuracy lost", f"not testable: {len(both)} paired events, needs 10", "")
    else:
        lost = beats(both["b2"].to_numpy(), both["model"].to_numpy())
        add(
            "Accuracy lost",
            "raised" if lost else "clear",
            f"model {both['model'].abs().mean():.2%} against B2 {both['b2'].abs().mean():.2%}"
            f" on {len(both)} events",
        )
    return out


def compare(ours: pd.DataFrame, theirs: pd.DataFrame, b2: pd.DataFrame) -> dict[str, Any]:
    """Another valuer against the scored model on the events both valued (K7, K8)."""
    cfg = _cfg()["outside"]
    rule = config.load("cutoffs")
    mine, other, base = _errors(ours), _errors(theirs), _errors(b2)
    both = pd.concat([mine, other, base], axis=1, keys=["ours", "theirs", "b2"])
    both = both.dropna(subset=["ours", "theirs"])
    out: dict[str, Any] = {"events": len(both)}
    if len(both) < 3:
        return out
    out["mae"] = float(both["theirs"].abs().mean())
    out["mae_ours"] = float(both["ours"].abs().mean())
    out["mae_b2"] = float(both["b2"].abs().mean())
    out["beats_ours"] = beats(both["theirs"].to_numpy(), both["ours"].to_numpy())
    corr = float(np.corrcoef(both["ours"], both["theirs"])[0, 1])
    limit = float(rule["model_selection"]["stack_max_error_correlation"])
    out["error_correlation"] = corr
    out["independent"] = bool(np.isfinite(corr) and corr < limit)
    # K8: where their value fell outside our band, is our own error larger?
    o = with_errors(ours).set_index(["fund_id", "as_of"])
    t = with_errors(theirs).set_index(["fund_id", "as_of"])[POINT].rename("their_point")
    j = o.join(t, how="inner").dropna(subset=BAND)
    outside = (j["their_point"] < j["p10"]) | (j["their_point"] > j["p90"])
    a, b = j.loc[outside, "abs_err"], j.loc[~outside, "abs_err"]
    out["disagreements"] = int(outside.sum())
    need = int(cfg["disagreement_min_events"])
    if len(a) >= need and len(b) >= need:
        p = float(stats.ttest_ind(a, b, equal_var=False, alternative="greater").pvalue)
        gain = float(a.mean() / b.mean() - 1) if b.mean() > 0 else float("nan")
        out["ours_when_disagreeing"], out["ours_otherwise"] = float(a.mean()), float(b.mean())
        out["disagreement_p"] = p
        out["disagreement_warns"] = bool(
            p < rule["beaten"]["diebold_mariano_p_below"]
            and gain >= rule["beaten"]["min_relative_loss_reduction"]
        )
    return out


def trade_scores(
    store: PointInTimeStore, records: pd.DataFrame, max_gap_days: float
) -> dict[str, Any]:
    """Trades of stakes on record against the bid, mid and ask standing when they traded."""
    everything = store.as_known(END_OF_TIME)
    trades = everything.latest("secondary_trades")
    out: dict[str, Any] = {"trades": 0, "matched": 0}
    if trades.empty or records.empty:
        return out
    trades = trades[
        trades["reference_nav"].notna()
        & (trades["deal_type"] != "portfolio")
        & trades["stake_id"].isin(records["stake_id"])
    ]
    out["trades"] = len(trades)
    if trades.empty:
        return out
    left = trades.sort_values("as_of").assign(stake_id=lambda d: d["stake_id"].astype(str))
    left["as_of"] = left["as_of"].astype("datetime64[ns, UTC]")
    right = records.dropna(subset=["price_mid"]).sort_values("valued_at")
    right = right.assign(stake_id=lambda d: d["stake_id"].astype(str))
    m = pd.merge_asof(
        left,
        right[["stake_id", "valued_at", "price_bid", "price_mid", "price_ask"]],
        left_on="as_of",
        right_on="valued_at",
        by="stake_id",
        direction="backward",
        tolerance=pd.Timedelta(days=max_gap_days),
    )
    m = m[m["valued_at"].notna() & (m["valued_at"] < m["known_at"])]
    out["matched"] = len(m)
    if m.empty:
        return out
    f = stake_factors(store, m.reset_index(drop=True))
    flows = everything.table("fund_cashflows")
    rows = []
    for t, share, fx in zip(m.to_dict("records"), f["share"], f["fx"], strict=True):
        paid = cash_price(t, flows, float(share)) * float(fx)
        if np.isfinite(paid) and paid > 0:
            rows.append(
                {
                    "between": t["price_bid"] <= paid <= t["price_ask"],
                    "err": t["price_mid"] / paid - 1.0,
                }
            )
    scored = pd.DataFrame(rows, columns=["between", "err"])
    out["scored"] = len(scored)
    if len(scored):
        out["between_bid_and_ask"] = float(scored["between"].mean())
        out["mid_mae"] = float(scored["err"].abs().mean())
        out["mid_mean_signed"] = float(scored["err"].mean())
    return out


# ---------------------------------------------------------------- the scorecard


def scorecard(
    records_dir: Path,
    data: Path,
    others: Mapping[str, Path] | None = None,
    cutoffs: Mapping[str, pd.Timestamp] | None = None,
    version: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """The scorecard (a dict that `render` prints) and the prospective record itself.

    `others`: outside valuers' answer files by name. `cutoffs`: for each, the end of its
    training data; it is scored only on values after that moment (K1). `version`: the model
    version to score, where the records hold several (default: the latest to emit)."""
    kept = load_records(records_dir)
    if kept.empty:
        raise ScorecardRefused(f"no valuation records under {records_dir}")
    outside = {name: load_answers(name, path) for name, path in (others or {}).items()}
    result, matched = build(kept, read_tables(data), outside, cutoffs, version)
    result["data"] = str(data)
    return result, matched


def build(
    kept: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    others: Mapping[str, pd.DataFrame] | None = None,
    cutoffs: Mapping[str, pd.Timestamp] | None = None,
    version: str | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """`scorecard` on records, tables and answers already read."""
    cfg = _cfg()
    gap, quarters = float(cfg["matching"]["max_gap_days"]), int(cfg["recent_quarters"])
    subject = version or str(kept.sort_values("valued_at")["valuer"].iloc[-1])
    if subject not in set(kept["valuer"]):
        raise ScorecardRefused(f"no record of model version {subject!r}")
    store = PointInTimeStore(tables)
    vol = market_vol(store)
    truth = selection_truth()
    events = with_truth(add_unsmoothed(nav_truth_events(store), store.as_known(END_OF_TIME)), truth)

    answered: dict[str, dict[str, Any]] = {}
    answers = [kept]
    for name, a in (others or {}).items():
        cut = (cutoffs or {}).get(name)
        for valuer, g in a.groupby("valuer"):
            ok = in_form(g)
            answered[str(valuer)] = {
                "requests": len(g),
                "in_form": int(ok.sum()),
                "rate": float(ok.mean()),
                "passes": bool(ok.mean() >= float(cfg["outside"]["answer_rate_min"])),
                "training_cutoff": str(cut) if cut is not None else None,
                "before_cutoff": int((g["valued_at"] <= cut).sum()) if cut is not None else 0,
            }
        a = a[in_form(a)]
        answers.append(a[a["valued_at"] > cut] if cut is not None else a)
    everyone = pd.concat(answers, ignore_index=True)
    matched = match(fund_level(store, everyone), events, gap)

    ours = matched[matched["valuer"] == subject]
    b2, b0 = baseline(store, ours, B2()), baseline(store, ours, B0())
    windows: dict[str, Any] = {}
    for key in WINDOWS:
        cut_ours = recent(ours, quarters) if key == "recent" else ours
        idx = cut_ours.index
        windows[key] = {
            "model": _score(store, cut_ours, vol),
            "B2": _score(store, b2.loc[idx], vol),
            "B0": _score(store, b0.loc[idx], vol),
        }
    ours_recent = recent(ours, quarters)
    result: dict[str, Any] = {
        "subject": subject,
        "spec_hashes": sorted(kept.loc[kept["valuer"] == subject, "spec_hash"].dropna().unique()),
        "data_hash": data_hash(tables),
        "truth": truth,
        "recent_quarters": quarters,
        "max_gap_days": gap,
        "thresholds": config.load("thresholds")["layer1"],
        "record": {
            "records": int((kept["valuer"] == subject).sum()),
            "first": str(kept.loc[kept["valuer"] == subject, "valued_at"].min()),
            "last": str(kept.loc[kept["valuer"] == subject, "valued_at"].max()),
            "truths_matched": len(ours),
            "truths_in_data": len(events),
        },
        "windows": windows,
        "triggers": triggers(
            windows["recent"]["model"],
            windows["all"]["model"],
            ours_recent,
            b2.loc[ours_recent.index],
        ),
        "trades": trade_scores(store, kept[kept["valuer"] == subject], gap),
        "others": {},
    }
    for valuer, theirs in matched[matched["valuer"] != subject].groupby("valuer"):
        row = compare(ours, theirs, b2)
        common = theirs.merge(ours[["fund_id", "as_of"]], on=["fund_id", "as_of"])
        row["coverage"] = _score(store, common, vol).get("coverage") if len(common) else None
        row["matched"] = len(theirs)
        row.update(answered.get(str(valuer), {}))
        result["others"][str(valuer)] = row
    for valuer, form in answered.items():  # a valuer with no matched truth is still listed
        result["others"].setdefault(valuer, {"events": 0, "matched": 0, **form})
    return result, matched


# ------------------------------------------------------------------- report


def _groups(m: dict[str, Any]) -> list[str]:
    lines = ["| Group | Events | MAE | 80% coverage |", "|---|---|---|---|"]
    for col, rows in (m.get("groups") or {}).items():
        for k, r in rows.items():
            lines.append(
                f"| {col}: {k} | {r['n']} | {_f(r['mae'], True)} | {_f(r.get('coverage'), True)} |"
            )
    return lines


def render(r: dict[str, Any]) -> str:
    rec, thr = r["record"], r["thresholds"]
    lines = [
        "# Scorecard: the prospective record",
        "",
        f"Model version `{r['subject']}` (specification"
        f" {', '.join(f'`{h[:12]}`' for h in r['spec_hashes']) or 'not stated'})."
        f" {rec['records']} valuation records from {rec['first'][:10]} to {rec['last'][:10]},"
        f" scored against data `{r['data_hash'][:12]}`.",
        "",
        f"{rec['truths_matched']} reported NAVs arrived after a record that stood at their"
        f" date (at most {r['max_gap_days']:g} days earlier, and before the NAV was known)."
        f" Truth: {LABELS[r['truth']]}. Each value below was emitted before its truth existed;"
        " nothing was refitted to produce this page.",
        "",
    ]
    for key, label in WINDOWS.items():
        w = r["windows"][key]
        m, b2 = w["model"], w["B2"]
        lines += [f"## Acceptance thresholds, {label.format(n=r['recent_quarters'])}", ""]
        if not m.get("n"):
            lines += ["No matched pairs.", ""]
            continue
        lines += acceptance_table(m, b2.get("mae", np.nan), b2.get("realised_bps", np.nan), thr)
        lines += [
            "",
            f"{m['n']:.0f} events on {m['n_dates']} valuation dates. B2 on the same events:"
            f" MAE {_f(b2.get('mae'), True)}; last NAV unchanged (B0):"
            f" {_f(w['B0'].get('mae'), True)}.",
            "",
            *_groups(m),
            "",
        ]
    lines += [
        "## Triggers",
        "",
        "| Trigger | State | Evidence |",
        "|---|---|---|",
        *[f"| {t['trigger']} | {t['state']} | {t['detail']} |" for t in r["triggers"]],
        "",
        "Predictable error and bias are read since the first record; bands and accuracy on"
        " the recent window. The triggers for a stress period, a broken feed and funds on new"
        " ground are read from the data audit and the records, not from this page. A trigger"
        " is a reason to review. It changes no record and no status.",
        "",
        "## Trades of stakes on record",
        "",
    ]
    t = r["trades"]
    if t.get("scored"):
        lines += [
            f"{t['scored']} trades had a record standing when they traded. The price paid fell"
            f" between bid and ask in {t['between_bid_and_ask']:.0%} of them (half is the"
            f" design). Mid against price paid: mean absolute error {t['mid_mae']:.1%}, mean"
            f" signed error {t['mid_mean_signed']:+.1%}.",
        ]
    else:
        lines += [
            f"None to score: {t['trades']} trades of stakes on record, {t['matched']} with a"
            " record standing when they traded.",
        ]
    lines += ["", "## Other valuers on the same events", ""]
    if not r["others"]:
        lines += ["None supplied."]
    else:
        lines += [
            "| Valuer | Answers in form | Events in common | Its MAE | Ours | B2 | Its 80%"
            " coverage | Error correlation with ours | Our error when it disagrees |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, o in r["others"].items():
            form = (
                f"{o['in_form']} of {o['requests']} ({'pass' if o['passes'] else 'fail'})"
                if "requests" in o
                else "kept records"
            )
            kind = "independent" if o.get("independent") else "same opinion"
            corr = (
                f"{o['error_correlation']:.2f} ({kind})"
                if "error_correlation" in o
                else "not testable"
            )
            dis = (
                f"{o['ours_when_disagreeing']:.1%} against {o['ours_otherwise']:.1%}"
                f" ({'a warning' if o['disagreement_warns'] else 'no warning'})"
                if "disagreement_p" in o
                else f"not testable: {o.get('disagreements', 0)} disagreements"
            )
            lines.append(
                f"| {name} | {form} | {o.get('events', 0)} | {_f(o.get('mae'), True)} |"
                f" {_f(o.get('mae_ours'), True)} | {_f(o.get('mae_b2'), True)} |"
                f" {_f(o.get('coverage'), True)} | {corr} | {dis} |"
            )
        cut = {n: o for n, o in r["others"].items() if o.get("training_cutoff")}
        for name, o in cut.items():
            lines += [
                "",
                f"`{name}` is scored only after its training cut-off"
                f" ({o['training_cutoff'][:10]}); {o['before_cutoff']} earlier answers were"
                " left out.",
            ]
        lines += [
            "",
            "A valuer whose errors move with ours is the same opinion twice. A disagreement is"
            " one of its values outside our 80% band. An outside value is never blended into"
            " the emitted value.",
        ]
    return "\n".join(lines) + "\n"


def write(result: dict[str, Any], matched: pd.DataFrame, out: Path) -> Path:
    """`scorecard.md`, `scorecard.json` and `prospective-record.parquet` in `out`."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "scorecard.md").write_text(render(result))
    (out / "scorecard.json").write_text(json.dumps(result, indent=2, default=str))
    matched.to_parquet(out / "prospective-record.parquet")
    return out / "scorecard.md"
