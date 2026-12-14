"""In-sample against out-of-sample accuracy for every learned model (F-26).

A model that scores far better on the data it was fitted on than on data it has not seen
is memorising, not learning. For each learned model this reports the error on its own
training rows, on each of k grouped folds (with their mean and spread), on the validation
window, and the gap between them; a model whose in-sample error is more than
`ml.evaluation.overfit_gap` below its out-of-sample error is flagged.

- Company models: every rung of the ladder, on the multiples and cap-rate tables.
- The fund model: the Kalman filter fitted once at the lock and replayed over its own
  training and validation events, against the walk-forward's estimates on the same events.
- The factor model: Dimson regressions fitted on the training window, scored on it and on
  the validation window, with the time-series diagnostics (stationarity, inputs that move
  together, residual tests) to run before trusting a regression.
- Layer 2's required-return models: the frozen time split of known trades.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from pe_model import config
from pe_model.backtest.interface import POINT
from pe_model.backtest.metrics import with_errors
from pe_model.backtest.splits import grouped_folds
from pe_model.evaluate import stat_tests as T
from pe_model.evaluate.datasets import LadderData, Windows
from pe_model.evaluate.metrics import regression
from pe_model.ml.ladder import MedianRule, rungs
from pe_model.run.truths import with_truth
from pe_model.store import PointInTimeStore, Snapshot

NAN = float("nan")


def overfit(in_mae: float, out_mae: float) -> bool | None:
    """True when the in-sample error is more than `overfit_gap` below the out-of-sample one."""
    gap = float(config.load("ml")["evaluation"]["overfit_gap"])
    if not (np.isfinite(in_mae) and np.isfinite(out_mae)) or out_mae <= 0:
        return None
    return bool(in_mae < (1.0 - gap) * out_mae)


def _fit(
    make: Callable[[], Any], x: pd.DataFrame, y: np.ndarray, numeric: Sequence[str] | None
) -> Any:
    model = make()
    model.fit(x if numeric is None else x[list(numeric)].to_numpy(dtype=float), y)
    return model


def _predict(model: Any, x: pd.DataFrame, numeric: Sequence[str] | None) -> np.ndarray:
    a = x if numeric is None else x[list(numeric)].to_numpy(dtype=float)
    return np.asarray(model.predict(a), dtype=float).ravel()


def in_out(
    make: Callable[[], Any],
    x: pd.DataFrame,
    y: np.ndarray,
    groups: pd.Series,
    numeric: Sequence[str] | None,
    k: int = 5,
    seed: int = 0,
    x_val: pd.DataFrame | None = None,
    y_val: np.ndarray | None = None,
) -> dict[str, Any]:
    """In-sample, k-fold (grouped) and validation accuracy of one model.

    `numeric=None` passes the whole frame to the model (the median rule reads its keys);
    otherwise only those columns, as an array.
    """
    y = np.asarray(y, dtype=float)
    model = _fit(make, x, y, numeric)
    out: dict[str, Any] = {"in_sample": regression(y, _predict(model, x, numeric))}
    k = min(k, int(groups.nunique()))
    oof = np.full(len(y), np.nan)
    folds = []
    if k >= 2:
        for tr, te in grouped_folds(groups.reset_index(drop=True), k=k, seed=seed):
            m = _fit(make, x.iloc[tr], y[tr], numeric)
            oof[te] = _predict(m, x.iloc[te], numeric)
            train_mae = float(np.mean(np.abs(_predict(m, x.iloc[tr], numeric) - y[tr])))
            folds.append(
                {
                    "n": len(te),
                    "train_mae": train_mae,
                    "test_mae": float(np.mean(np.abs(oof[te] - y[te]))),
                }
            )
    out["cross_validated"] = regression(y, oof)
    out["folds"] = folds
    test_maes = [f["test_mae"] for f in folds]
    out["cv_mae_sd"] = float(np.std(test_maes, ddof=1)) if len(test_maes) > 1 else NAN
    if x_val is not None and y_val is not None and len(y_val):
        out["validation"] = regression(y_val, _predict(model, x_val, numeric))
    else:
        out["validation"] = None
    in_mae, cv_mae = out["in_sample"]["mae"], out["cross_validated"]["mae"]
    out["gap"] = cv_mae - in_mae
    out["overfit"] = overfit(in_mae, cv_mae)
    return out


# ------------------------------------------------------------------ company models


def ladder_in_out(data: LadderData, w: Windows) -> dict[str, Any]:
    """Every rung of the ladder on the training rows, scored in sample, on grouped folds and
    on the validation window."""
    seg = w.label(data.as_of).to_numpy()
    tr, va = data.subset(seg == "train"), data.subset(seg == "validation")
    out: dict[str, Any] = {"n_train": len(tr.y), "n_validation": len(va.y), "rungs": {}}
    if len(tr.y) < 20:
        out["not_testable"] = f"{len(tr.y)} training rows"
        return out
    folds = int(config.load("ml")["ladder"]["folds"])
    seed = int(config.load("ml")["ladder"]["random_state"])
    xv = va.x if len(va.y) else None
    yv = va.y if len(va.y) else None
    out["rungs"]["median_rule"] = in_out(
        lambda: MedianRule(data.median_keys), tr.x, tr.y, tr.groups, None, folds, seed, xv, yv
    )
    for r in rungs(data.monotone, len(tr.y)):
        out["rungs"][r.name] = in_out(
            r.make, tr.x, tr.y, tr.groups, data.numeric, folds, seed, xv, yv
        )
    return out


# ----------------------------------------------------------------------- fund model


def fund_in_out(
    store: PointInTimeStore,
    walk: pd.DataFrame,
    lock: pd.Timestamp,
    truths: Sequence[str],
    fitted: Any | None = None,
) -> dict[str, Any]:
    """The filter fitted once at the lock, replayed over the events it was fitted on,
    against the walk-forward's estimates of the same events (`layer1.point`).

    `walk`: the fit's walk-forward rows with their truths (`walk-truths.parquet`).
    `fitted`: a fitted `FundValuer` (default: the Kalman filter, fitted at the lock).
    """
    if fitted is None:
        from pe_model.layer1.model import IndexFilter

        fitted = IndexFilter()
        fitted.fit(store.as_known(lock), None)
    ev = walk[walk["segment"].isin(["train", "validation"])]
    parts = []
    for at, g in ev.groupby("as_of", sort=True):
        when = pd.Timestamp(cast(Any, at))
        est = fitted.value(store.as_known(when), list(g["fund_id"].unique()))
        parts.append(
            g.merge(
                est[[POINT]].rename(columns={POINT: "in_sample"}),
                left_on="fund_id",
                right_index=True,
                how="left",
            )
        )
    d = pd.concat(parts, ignore_index=True) if parts else ev.assign(in_sample=np.nan)
    d = d[np.isfinite(d["in_sample"]) & np.isfinite(d["layer1.point"])]
    out: dict[str, Any] = {}
    for truth in truths:
        res: dict[str, Any] = {}
        for seg in ("train", "validation"):
            s = with_truth(d[d["segment"] == seg], truth).drop(columns=[POINT], errors="ignore")
            ins = with_errors(s.assign(**{POINT: s["in_sample"]}))
            wf = with_errors(s.assign(**{POINT: s["layer1.point"]}))
            m_in = float(ins["abs_err"].mean()) if len(ins) else NAN
            m_wf = float(wf["abs_err"].mean()) if len(wf) else NAN
            res[seg] = {
                "n": len(ins),
                "in_sample_mae": m_in,
                "in_sample_mean_signed": float(ins["rel_err"].mean()) if len(ins) else NAN,
                "walk_forward_mae": m_wf,
                "walk_forward_mean_signed": float(wf["rel_err"].mean()) if len(wf) else NAN,
                "gap": m_wf - m_in,
                "overfit": overfit(m_in, m_wf),
            }
        out[truth] = res
    return out


# --------------------------------------------------------------------- factor model


def factor_in_out(snap: Snapshot, w: Windows) -> dict[str, Any]:
    """Dimson regressions fitted on the training window and scored on it and on validation,
    per strategy, with the diagnostics a time-series regression needs."""
    from pe_model.layer1 import unsmooth as U
    from pe_model.layer1.factor_model import _panel, fit_dimson
    from pe_model.layer1.factors import design
    from pe_model.layer1.returns import reported_returns

    cfg = config.load("layer1")["unsmoothing"]
    rr = reported_returns(snap)
    strategy = snap.latest("funds").set_index("fund_id")["strategy"]
    train = rr[w.label(rr["as_of"]).to_numpy() == "train"]
    if train.empty:
        return {"not_testable": "no training returns"}
    smoothing = U.fit_by_strategy(train, strategy, cfg["kind"], cfg["min_obs_per_strategy"])
    panel = U.unsmooth_panel(rr, smoothing, strategy)
    quarters = pd.DatetimeIndex(sorted(panel["as_of"].unique()))
    designs = {str(s): design(snap, str(s), quarters) for s in strategy.dropna().unique()}
    seg = w.label(panel["as_of"]).to_numpy()
    betas = fit_dimson(panel[seg == "train"], designs, strategy)
    out: dict[str, Any] = {}
    for s, df in _panel(panel, designs, strategy).items():
        cols = list(designs[s].columns)
        df = df.assign(segment=w.label(df["as_of"]).to_numpy())
        df["y_hat"] = _factor_predict(betas, df, cols, s)
        res: dict[str, Any] = {"factors": cols}
        tr, va = df[df["segment"] == "train"], df[df["segment"] == "validation"]
        res["in_sample"] = regression(tr["y"], tr["y_hat"])
        res["validation"] = regression(va["y"], va["y_hat"])
        res["gap"] = res["validation"]["mae"] - res["in_sample"]["mae"]
        res["overfit"] = overfit(res["in_sample"]["mae"], res["validation"]["mae"])
        res["diagnostics"] = _factor_diagnostics(tr, cols)
        out[s] = res
    return out


def _factor_predict(betas: Any, df: pd.DataFrame, cols: list[str], strategy: str) -> np.ndarray:
    x = df[cols].to_numpy(dtype=float)
    pred = np.full(len(df), np.nan)
    fids = df["fund_id"].to_numpy()
    for i, fid in enumerate(fids):
        if fid in betas.coef.index:
            c = betas.coef.loc[fid].reindex(cols).to_numpy(dtype=float)
            a = float(betas.alpha[fid])
        elif strategy in betas.strategy_coef:
            c = betas.strategy_coef[strategy].reindex(cols).to_numpy(dtype=float)
            a = float(betas.strategy_alpha[strategy])
        else:
            continue
        pred[i] = a + float(np.nansum(c * x[i]))
    return pred


def _factor_diagnostics(tr: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    """Stationarity of the strategy's mean return and of each factor (one value per
    quarter: factors vary by date only), inputs that move together, and the residuals of
    the regression on the training window."""
    by_q = tr.groupby("as_of")
    out: dict[str, Any] = {
        "stationarity": {"return": T.stationarity(by_q["y"].mean().to_numpy())},
        "vif": T.vif(by_q[cols].first()),
    }
    for c in cols:
        if c.endswith("_l0"):  # lags of one factor are the same series shifted
            out["stationarity"][c.removesuffix("_l0")] = T.stationarity(by_q[c].first().to_numpy())
    resid = (tr["y"] - tr["y_hat"]).to_numpy(dtype=float)
    out["jarque_bera"] = T.jarque_bera(resid)
    out["ljung_box"] = T.ljung_box((tr["y"] - tr["y_hat"]).groupby(tr["as_of"]).mean().to_numpy())
    out["breusch_pagan"] = T.breusch_pagan(resid, tr[cols].to_numpy(dtype=float))
    return out


# ------------------------------------------------------------------------- Layer 2


def layer2_in_out(
    snap: Snapshot, labels: pd.DataFrame, listed: pd.DataFrame | None
) -> dict[str, Any]:
    """Each required-return model fitted on the earlier trades of the frozen time split,
    scored on them and on the later ones (`layer2.selection.validation_share`)."""
    from pe_model.layer2.features import STRATEGIES
    from pe_model.layer2.model import Layer2
    from pe_model.layer2.pacing import fit_pacing
    from pe_model.layer2.required_return import Fallback

    if not len(labels):
        return {"not_testable": "no labelled trades", "n": 0}
    known = labels[pd.to_datetime(labels["known_at"], utc=True) <= snap.at].sort_values("as_of")
    share = float(config.load("layer2")["selection"]["validation_share"])
    cut = round(len(known) * (1.0 - share))
    tr, va = known.iloc[:cut], known.iloc[cut:]
    out: dict[str, Any] = {"n_train": len(tr), "n_validation": len(va), "models": {}}
    if len(tr) < 10 or len(va) < 10:
        out["not_testable"] = "fewer than 10 trades on a side of the split"
        return out
    end = pd.Timestamp(tr["as_of"].max())
    lis = None
    if listed is not None and len(listed):
        lis = listed[
            (pd.to_datetime(listed["known_at"], utc=True) <= snap.at)
            & (pd.to_datetime(listed["as_of"], utc=True) <= end)
        ]
    defaults = config.load("layer2")["pacing"]["defaults"]
    growth = {s: float(fit_pacing(snap, s, defaults).growth) for s in STRATEGIES}

    def score(predict: Callable[[pd.DataFrame], np.ndarray]) -> dict[str, Any]:
        y_tr = tr["implied_return"].to_numpy(dtype=float)
        y_va = va["implied_return"].to_numpy(dtype=float)
        r_in, r_va = regression(y_tr, predict(tr)), regression(y_va, predict(va))
        return {
            "in_sample": r_in,
            "validation": r_va,
            "gap": r_va["mae"] - r_in["mae"],
            "overfit": overfit(r_in["mae"], r_va["mae"]),
        }

    fb = Fallback()
    if lis is not None and len(lis):
        fb.fit(tr, lis.groupby("as_of")["listed_discount"].mean())
    out["models"]["fallback"] = score(
        lambda rows: np.asarray(fb.predict(rows, rows["strategy"].map(growth).astype(float))[0])
    )
    cut_cfg = config.load("cutoffs")["model_selection"]
    names = ["hierarchical"]
    if config.load("layer2")["listed"]["pool"] and lis is not None and len(lis):
        names.append("hierarchical_pooled")
    if len(known) >= cut_cfg["layer2_boosted_min_trades"]:
        names.append("boosted")
    if len(known) >= cut_cfg["layer2_network_min_trades"]:
        names.append("network")

    def predictor(model: Any) -> Callable[[pd.DataFrame], np.ndarray]:
        return lambda rows: np.asarray(model.predict(rows)[0])

    l2 = Layer2()
    for name in names:
        out["models"][name] = score(predictor(l2._make(name, tr, None, lis)))
    return out
