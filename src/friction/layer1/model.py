"""Layer 1 fair value: the filter that reconciles reported NAVs, public factors and the
bottom-up holdings value. A FundValuer, scored by the harness.

`Layer1` is the return-index filter (D-17). `LevelFilter`, the first version with
a gross-value state, is kept for the record and for comparison (logs/findings.md F-04)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from friction import config
from friction.backtest.interface import POINT, QUANTILES
from friction.layer1 import filter as KF
from friction.layer1.factors import move
from friction.layer1.holdings.bottom_up import BottomUp, Z, _Tables
from friction.layer1.net import CONTRIBUTIONS, _years, fund_terms
from friction.layer1.nowcast import FactorNowcast
from friction.layer1.unsmooth import Smoothing
from friction.store import Snapshot
from friction.waterfall import Ledger, Terms

QUARTER = pd.DateOffset(months=3)


def _weights(model: Smoothing | None) -> np.ndarray:
    """Reported log level = weights · (x_k, x_{k-1}, x_{k-2}). Geltner's infinite tail is
    truncated at two lags and renormalised."""
    if model is None:
        return np.array([1.0, 0.0, 0.0])
    if model.kind == "glm":
        return np.array(model.theta, dtype=float)
    phi = model.phi
    w = np.array([1 - phi, phi * (1 - phi), phi * phi])
    return w / w.sum()


def _gross_for_net(led: Ledger, at: float, net: float) -> float:
    """Gross value whose LP share is `net` now (bisection; LP share rises with gross)."""
    if net <= 0:
        return 0.0
    lo, hi = net, net * 2.0
    while float(led.net_value(at, hi)) < net:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(led.net_value(at, mid)) >= net:
            hi = mid
        else:
            lo = mid
    return hi


def factor_lag_weights(snap: Snapshot, window_start: pd.Timestamp | None) -> dict[str, np.ndarray]:
    """How reported NAVs spread a market move over this and the next two quarters.

    Pooled per strategy: reported log returns on the strategy's main factor at lags 0-2.
    Measurement noise in marks is unrelated to the market, so unlike autocorrelations these
    weights are not pulled toward 'no smoothing' by it (logs/findings.md, F-01).
    """
    import statsmodels.api as sm

    from friction.layer1.factors import design, strategy_factors
    from friction.layer1.returns import reported_returns

    rr = reported_returns(snap)
    if window_start is not None:
        rr = rr[rr["as_of"] >= window_start]
    funds = snap.latest("funds").set_index("fund_id")["strategy"]
    rr = rr.assign(strategy=rr["fund_id"].map(funds), y=np.log1p(rr["ret"].clip(lower=-0.99)))
    out: dict[str, np.ndarray] = {}
    for strategy, g in rr.groupby("strategy"):
        factors = strategy_factors(str(strategy))
        main = next(iter(factors))
        d = design(snap, str(strategy), pd.DatetimeIndex(sorted(g["as_of"].unique())))
        cols = [f"{main}_l{k}" for k in range(3) if f"{main}_l{k}" in d.columns]
        if len(cols) < 3:
            continue
        j = g.merge(d[cols], left_on="as_of", right_index=True).dropna(subset=cols)
        if len(j) < 30:
            continue
        fit = sm.OLS(
            j["y"].to_numpy(), sm.add_constant(j[cols].to_numpy(), has_constant="add")
        ).fit()
        b = np.maximum(np.asarray(fit.params[1:]), 0.0)
        if b.sum() > 0.2:
            out[str(strategy)] = b / b.sum()
    return out


class LevelFilter:
    def __init__(self, use_bottom_up: bool = True, estimator: str = "dimson") -> None:
        self.use_bottom_up = use_bottom_up
        self.name = "layer1-level" if use_bottom_up else "layer1-level-topdown"
        self.top = FactorNowcast(estimator)  # type: ignore[arg-type]
        self.bottom = BottomUp()
        self.cfg: dict[str, Any] = config.load("layer1")["filter"]
        self.traces: dict[str, KF.FilterTrace] = {}
        self.innovations: list[float] = []

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        self.top.fit(snap, window_start)
        if self.use_bottom_up:
            self.bottom.fit(snap, window_start)
        self.obs_weights = (
            factor_lag_weights(snap, window_start)
            if self.cfg["nav_weights"] == "factor_lags"
            else {}
        )

    # --------------------------------------------------------------- one fund

    def _fund(
        self,
        snap: Snapshot,
        fid: str,
        strategy: str,
        manager: str,
        nav: pd.DataFrame,
        flows: pd.DataFrame,
        terms: Terms,
        bottom_gross: tuple[float, float] | None,
    ) -> KF.Gaussian | None:
        betas = self.top.betas
        if betas is None or nav.empty:
            return None
        alpha, sens, sigma = betas.total(fid, strategy)
        q_var = (sigma if np.isfinite(sigma) else self.cfg["default_quarterly_sigma"]) ** 2
        w = self.obs_weights.get(strategy)
        if w is None:
            w = _weights(self.top.smoothing.get(strategy))
        bias = -self.bottom.effect(manager, strategy) if self.use_bottom_up else 0.0
        r_nav = self.cfg["nav_obs_sd"] ** 2

        nav = nav.sort_values("as_of")
        first = pd.Timestamp(nav["as_of"].iloc[0])
        grid = list(pd.DatetimeIndex(nav["as_of"]))
        nxt = grid[-1] + QUARTER
        while nxt <= snap.at:
            grid.append(nxt)
            nxt = nxt + QUARTER
        nav_by_date = dict(zip(pd.DatetimeIndex(nav["as_of"]), nav["nav"], strict=True))

        flows = flows.sort_values("as_of")
        led = Ledger.empty(terms)
        fi = 0
        trace = KF.FilterTrace()

        def absorb(until: pd.Timestamp) -> float:
            """Feed flows up to `until` into the ledger; return their net gross effect."""
            nonlocal fi
            gross_flow = 0.0
            while fi < len(flows) and flows["as_of"].iloc[fi] <= until:
                f = flows.iloc[fi]
                t = _years(pd.Timestamp(f["as_of"]))
                if f["flow_type"] == "capital_call":
                    led.contribute(t, float(f["amount"]))
                    gross_flow += float(f["amount"])
                elif f["flow_type"] in CONTRIBUTIONS:
                    led.contribute(t, float(f["amount"]))
                elif f["flow_type"] == "distribution":
                    gp = led.record_lp_distribution(t, float(f["amount"]))
                    gross_flow -= float(f["amount"]) + gp
                fi += 1
            return gross_flow

        absorb(first)
        g0 = _gross_for_net(led, _years(first), float(nav["nav"].iloc[0]))
        if g0 <= 0:
            return None
        state = KF.initial(np.log(g0) - bias, self.cfg["initial_log_sd"] ** 2)
        prev = first
        for q in grid[1:]:
            flow = absorb(q)
            drift = alpha + sum(
                b * float(np.nan_to_num(move(snap, f, pd.Series([prev]), q)[0]))
                for f, b in sens.items()
            )
            before = float(state.mean[0])
            state = KF.predict(state, drift, flow, q_var)
            trace.add("factors", float(state.mean[0]) - before)
            y = nav_by_date.get(q)
            if y is not None and y > 0:
                g = _gross_for_net(led, _years(q), float(y))
                before = float(state.mean[0])
                state, z = KF.update(state, w, float(np.log(g)), bias, r_nav)
                self.innovations.append(z)
                trace.add("reported_nav", float(state.mean[0]) - before)
            prev = q
        # Roll from the last quarter end to now, at full sensitivity.
        flow = absorb(snap.at)
        frac = max((snap.at - prev).total_seconds() / 86400 / 91.3125, 0.0)
        drift = alpha * frac + sum(
            b * float(np.nan_to_num(move(snap, f, pd.Series([prev]), snap.at)[0]))
            for f, b in sens.items()
        )
        before = float(state.mean[0])
        state = KF.roll(state, drift, flow, q_var * max(frac, 1e-3))
        trace.add("factors", float(state.mean[0]) - before)
        if bottom_gross is not None and bottom_gross[0] > 0:
            before = float(state.mean[0])
            r_bu = bottom_gross[1] + self.cfg["bottom_up_floor_sd"] ** 2
            state, _ = KF.update(
                state, np.array([1.0, 0.0, 0.0]), float(np.log(bottom_gross[0])), 0.0, r_bu
            )
            trace.add("bottom_up", float(state.mean[0]) - before)
        self.traces[fid] = trace
        self._ledger = led
        return state

    # ------------------------------------------------------------------ value

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        funds = snap.latest("funds").set_index("fund_id")
        nav_all = snap.latest("fund_nav")
        flows_all = snap.table("fund_cashflows")
        flows_all = flows_all[flows_all["as_of"] <= snap.at]
        tables = _Tables(snap) if self.use_bottom_up else None
        rows: dict[str, dict[str, float]] = {}
        for fid in fund_ids:
            if fid not in funds.index:
                rows[fid] = {POINT: np.nan}
                continue
            strategy = str(funds.at[fid, "strategy"])
            manager = str(funds.at[fid, "manager_id"])
            terms, _ = fund_terms(snap, fid)
            if terms.carry_type == "deal_by_deal":
                from dataclasses import replace

                terms = replace(terms, carry_type="whole_fund")
            bottom = None
            if tables is not None:
                hvs, _ = self.bottom.holdings(snap, fid, tables)
                gross = sum(h.value for h in hvs)
                if hvs and gross > 0:
                    bottom = (gross, sum((h.value / gross) ** 2 * h.log_var for h in hvs))
            state = self._fund(
                snap,
                fid,
                strategy,
                manager,
                nav_all[nav_all["fund_id"] == fid],
                flows_all[flows_all["fund_id"] == fid],
                terms,
                bottom,
            )
            if state is None:
                rows[fid] = {POINT: np.nan}
                continue
            m, sd = float(state.mean[0]), float(np.sqrt(max(state.cov[0, 0], 0.0)))
            draws = np.exp(m + np.array(list(Z.values())) * sd)
            net = self._ledger.net_value(_years(snap.at), draws)
            row = {QUANTILES[q]: float(v) for q, v in zip(Z, np.atleast_1d(net), strict=True)}
            row[POINT] = row["p50"]
            row["gross"] = float(np.exp(m))
            row["log_sd"] = sd
            rows[fid] = row
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("fund_id")


class IndexFilter(LevelFilter):
    """The filter in return-index space (logs/findings.md, F-05).

    Smoothing acts on returns, not on levels that jump with cash flows. The state is the
    log of the fund's true LP return index u; the reported return index O (cumulated
    reported quarterly returns, net of flows) is read as θ0 u_k + θ1 u_{k-1} + θ2 u_{k-2}.
    Value now = NAV_K · exp(u_now - O_K - b) + LP flows since the last NAV date K.
    """

    def __init__(self, use_bottom_up: bool = True, estimator: str = "dimson") -> None:
        super().__init__(use_bottom_up, estimator)
        self.name = "layer1" if use_bottom_up else "layer1-topdown"
        self.noise: dict[str, tuple[float, float]] = {}
        self.components: dict[str, dict[str, float]] = {}

    def fit(self, snap: Snapshot, window_start: pd.Timestamp | None) -> None:
        super().fit(snap, window_start)
        self.noise = calibrate_noise(self, snap) if self.cfg["calibrate_noise"] else {}

    def _infer(
        self,
        strategy: str,
        steps: list[tuple[float, float]],
        w: np.ndarray,
        q_var: float,
        r_var: float,
        roll_drift: float,
        roll_q: float,
        bu: tuple[float, float] | None,
    ) -> np.ndarray:
        """Quantiles (at Z) of today's log true index relative to the reported index base."""
        state = KF.initial(0.0, self.cfg["initial_log_sd"] ** 2)
        for drift, o in steps:
            state = KF.predict(state, drift, 0.0, q_var)
            state, z = KF.update(state, w, o, 0.0, r_var)
            self.innovations.append(z)
        state = KF.roll(state, roll_drift, 0.0, roll_q)
        if bu is not None:
            state, _ = KF.update(state, np.array([1.0, 0.0, 0.0]), bu[0], 0.0, bu[1])
        m, sd = float(state.mean[0]), float(np.sqrt(max(state.cov[0, 0], 0.0)))
        return m + np.array(list(Z.values())) * sd

    def value(self, snap: Snapshot, fund_ids: Sequence[str]) -> pd.DataFrame:
        from friction.backtest.baselines import dated_flows, rollforward
        from friction.layer1.net import lp_net_value
        from friction.layer1.returns import reported_returns

        funds = snap.latest("funds").set_index("fund_id")
        rr_all = reported_returns(snap)
        rf = rollforward(snap, fund_ids)
        recs: dict[Any, dict[Any, Any]] = rf.to_dict("index")
        flows_by_fund = {str(k): g for k, g in dated_flows(snap, rf).groupby("fund_id")}
        tables = _Tables(snap) if self.use_bottom_up else None
        rows: dict[str, dict[str, float]] = {}
        betas = self.top.betas
        for fid in fund_ids:
            if fid not in funds.index or betas is None:
                rows[fid] = {POINT: np.nan}
                continue
            if pd.isna(recs[fid]["nav"]):
                rows[fid] = flow_peer_value(snap, fid, funds) or peer_value(snap, fid, funds)
                continue
            strategy = str(funds.at[fid, "strategy"])
            manager = str(funds.at[fid, "manager_id"])
            alpha, sens, sigma = betas.total(fid, strategy)
            q_var = (sigma if np.isfinite(sigma) else self.cfg["default_quarterly_sigma"]) ** 2
            r_sd, q_scale = self.noise.get(strategy, (self.cfg["nav_obs_sd"], 1.0))
            q_var *= q_scale
            w = self.obs_weights.get(strategy)
            if w is None:
                w = _weights(self.top.smoothing.get(strategy))
            bias = -self.bottom.effect(manager, strategy) if self.use_bottom_up else 0.0
            nav_k, nav_at = float(recs[fid]["nav"]), pd.Timestamp(recs[fid]["nav_as_of"])
            rr = rr_all[(rr_all["fund_id"] == fid) & (rr_all["as_of"] <= nav_at)].sort_values(
                "as_of"
            )
            # Keep the unbroken run of quarterly returns ending at the last NAV.
            if len(rr) and rr["as_of"].iloc[-1] != nav_at:
                rr = rr.iloc[0:0]
            o = 0.0
            steps: list[tuple[float, float]] = []
            prev = pd.Timestamp(rr["prev_as_of"].iloc[0]) if len(rr) else nav_at
            for _, r in rr.iterrows():
                q = pd.Timestamp(r["as_of"])
                drift = alpha + sum(
                    b * float(np.nan_to_num(move(snap, f, pd.Series([prev]), q)[0]))
                    for f, b in sens.items()
                )
                o += float(np.log1p(max(r["ret"], -0.99)))
                steps.append((drift, o))
                prev = q
            frac = max((snap.at - prev).total_seconds() / 86400 / 91.3125, 0.0)
            roll_drift = alpha * frac + sum(
                b * float(np.nan_to_num(move(snap, f, pd.Series([prev]), snap.at)[0]))
                for f, b in sens.items()
            )
            roll_q = q_var * max(frac, 1e-3)
            scale = nav_k * np.exp(-o - bias)
            # Each flow since the last NAV grows (or would have grown) from its own date to
            # now at the expected drift, as the value it came out of does; adding flows at
            # face value would leave a paid-out fund compounding the cash it distributed.
            flows = -float(recs[fid]["fees_accrued"])
            fl = flows_by_fund.get(fid)
            if fl is not None and len(fl):
                starts = pd.Series(pd.to_datetime(fl["as_of"], utc=True).to_numpy())
                frac_i = (snap.at - starts).dt.total_seconds().to_numpy() / 86400 / 91.3125
                drift_i = alpha * np.maximum(frac_i, 0.0)
                for f, b in sens.items():
                    drift_i = drift_i + b * np.nan_to_num(move(snap, f, starts, snap.at))
                flows += float(np.sum(fl["signed"].to_numpy(dtype=float) * np.exp(drift_i)))
            look_share = 0.0
            bu: tuple[float, float] | None = None
            if tables is not None:
                hvs, look = self.bottom.holdings(snap, fid, tables)
                gross = sum(h.value for h in hvs)
                if hvs and gross > 0:
                    look_share = sum(h.value for h in hvs if look.get(h.company_id)) / gross
                    lv = sum((h.value / gross) ** 2 * h.log_var for h in hvs)
                    net_bu = float(
                        np.atleast_1d(
                            lp_net_value(
                                snap, fid, np.array([gross]), {h.company_id: h.value for h in hvs}
                            )[0]
                        )[0]
                    )
                    if net_bu - flows > 0 and scale > 0:
                        bu = (
                            float(np.log((net_bu - flows) / scale)),
                            lv + self.cfg["bottom_up_floor_sd"] ** 2,
                        )
            u = self._infer(strategy, steps, w, q_var, r_sd**2, roll_drift, roll_q, bu)
            u_nobu = (
                self._infer(strategy, steps, w, q_var, r_sd**2, roll_drift, roll_q, None)
                if bu is not None
                else u
            )
            # Log components of value against the reported NAV, for attribution.
            self.components[fid] = {
                "market": float(roll_drift),
                "catch_up": float(u_nobu[2] - o - roll_drift),
                "holdings": float(u[2] - u_nobu[2] - bias),
            }
            sd = float((u[-1] - u[0]) / (2 * Z[0.90]))
            # A stake's share of net assets cannot be negative, however large the
            # distributions since the last NAV.
            vals = np.maximum(scale * np.exp(u) + flows, 0.0)
            row = {QUANTILES[q]: float(v) for q, v in zip(Z, vals, strict=True)}
            row[POINT] = row["p50"]
            row["log_sd"] = sd
            row["look_through_share"] = look_share
            row["tier"] = 1.0 if look_share > 0 else 2.0
            rows[fid] = row
        return pd.DataFrame.from_dict(rows, orient="index").rename_axis("fund_id")


class ParticleIndexFilter(IndexFilter):
    """The return-index filter with a particle filter for the strategies listed in
    `filter.particle_strategies`; others keep the Kalman filter."""

    def __init__(
        self,
        use_bottom_up: bool = True,
        estimator: str = "dimson",
        strategies: Sequence[str] | None = None,
    ) -> None:
        super().__init__(use_bottom_up, estimator)
        self.name = "layer1-particle"
        pf = self.cfg["particle"]
        self.particle_strategies = set(strategies if strategies is not None else pf["strategies"])

    def _infer(
        self,
        strategy: str,
        steps: list[tuple[float, float]],
        w: np.ndarray,
        q_var: float,
        r_var: float,
        roll_drift: float,
        roll_q: float,
        bu: tuple[float, float] | None,
    ) -> np.ndarray:
        if strategy not in self.particle_strategies:
            return super()._infer(strategy, steps, w, q_var, r_var, roll_drift, roll_q, bu)
        from friction.layer1.particle import particle_index

        pf = self.cfg["particle"]
        return particle_index(
            steps,
            w,
            q_var,
            r_var,
            roll_drift,
            roll_q,
            bu,
            list(Z),
            pf["n"],
            pf["nu"],
            self.cfg["initial_log_sd"],
            pf["seed"],
        )


Layer1 = IndexFilter


def _age(row: Mapping[Any, Any], t: pd.Timestamp) -> float:
    """Fund age in years at `t`, from first close (or 1 January of the vintage year)."""
    start = row.get("first_close")
    if start is None or pd.isna(start):
        start = pd.Timestamp(f"{int(row['vintage_year'])}-01-01", tz="UTC")
    return float((t - pd.Timestamp(start)).total_seconds() / 86400 / 365.25)


def _info_time(snap: Snapshot, *tables: pd.DataFrame) -> pd.Timestamp:
    """When the inputs of a cohort value last changed: the latest knowledge time among the
    given tables' records (never after the snapshot). The cohort is read at the fund's age
    at this time, not on the clock, so between new information the value moves only with
    the public index: reading it on the clock made the nearest peer report switch as the
    fund aged, a jump at a time anyone could foresee (F-16)."""
    known = [pd.Timestamp(cast(Any, t["known_at"].max())) for t in tables if len(t)]
    known = [k for k in known if pd.notna(k)]
    return min(max(known), snap.at) if known else snap.at


def _compounded(
    flows: pd.DataFrame, index: pd.Series, t: pd.Timestamp, sign: Mapping[str, float]
) -> tuple[float, float]:
    """Calls and distributions up to `t`, each grown by `index` from its own date to `t`."""
    f = flows[flows["as_of"] <= t]
    if f.empty:
        return 0.0, 0.0
    growth = np.ones(len(f))
    if len(index):
        at_t = float(cast(Any, index.asof(t)))
        then = np.array([float(cast(Any, index.asof(d))) for d in f["as_of"]])
        with np.errstate(divide="ignore", invalid="ignore"):
            g = at_t / then
        growth = np.where(np.isfinite(g) & (g > 0), g, 1.0)
    s = f["flow_type"].map(sign).to_numpy(dtype=float)
    a = f["amount"].to_numpy(dtype=float) * growth
    return float(a[s > 0].sum()), float(a[s < 0].sum())


def flow_peer_value(snap: Snapshot, fid: str, funds: pd.DataFrame) -> dict[str, float] | None:
    """A fund with cash flows but no NAV yet (its first report is still to come) is valued
    from its own flows: value = m x (calls grown by the strategy index) - (distributions
    grown by the index), where m is the cohort's (NAV + grown distributions) / grown calls
    at the same age (D-22). None if the fund has called nothing or the cohort is too small;
    the caller then falls back to `peer_value`."""
    from friction.backtest.baselines import strategy_index_series

    cfg = config.load("layer1")["peer"]
    rf = config.load("baselines")["rollforward"]
    sign = {**{t: 1.0 for t in rf["add"]}, **{t: -1.0 for t in rf["subtract"]}}
    if fid not in funds.index:
        return None
    me: dict[Any, Any] = funds.loc[fid].to_dict()
    index = strategy_index_series(snap, str(me["strategy"]))
    flows = snap.latest("fund_cashflows")
    flows = flows[flows["flow_type"].isin(list(sign))]
    calls, dists = _compounded(flows[flows["fund_id"] == fid], index, snap.at, sign)
    if calls <= 0:
        return None
    navs = snap.latest("fund_nav")
    age = _age(me, _info_time(snap, funds, navs, flows))
    peers = funds[(funds["strategy"] == me["strategy"]) & (funds.index != fid)]
    ms, gaps = [], []
    for pid, prow in peers.to_dict("index").items():
        n = navs[navs["fund_id"] == pid]
        if n.empty:
            continue
        ages = n["as_of"].map(lambda t, r=prow: _age(r, pd.Timestamp(t))).to_numpy(dtype=float)
        j = int(np.argmin(np.abs(ages - age)))
        if abs(float(ages[j]) - age) > cfg["age_tolerance_years"]:
            continue
        rec = n.iloc[j].to_dict()
        c, d = _compounded(flows[flows["fund_id"] == pid], index, pd.Timestamp(rec["as_of"]), sign)
        if c <= 0:
            continue
        ms.append((float(rec["nav"]) + d) / c)
        gaps.append(abs(float(prow["vintage_year"]) - float(me["vintage_year"])))
    m_all, g_all = np.array(ms), np.array(gaps)
    m, window = m_all[:0], float("nan")
    for w in [*cfg["vintage_windows"], None]:
        m = m_all if w is None else m_all[g_all <= w]
        window = float("inf") if w is None else float(w)
        if len(m) >= cfg["min_cohort"]:
            break
    if len(m) < cfg["min_cohort"]:
        return None
    vals = np.maximum(np.quantile(m, list(Z)) * calls - dists, 0.0)
    row = {QUANTILES[q]: float(v) for q, v in zip(Z, vals, strict=True)}
    row[POINT] = row["p50"]
    row["tier"] = 3.0
    row["cohort_window_years"] = window
    row["cohort_size"] = float(len(m))
    return row


def peer_value(snap: Snapshot, fid: str, funds: pd.DataFrame) -> dict[str, float]:
    """Tier 3: a fund with no reported NAV is valued as its cohort.

    Value per unit committed follows a J-curve with fund age, so each peer contributes its
    reported NAV / commitments at the same age as this fund (nearest report within
    `age_tolerance_years`), moved to now by the strategy index. The cohort's median and
    spread, applied to this fund's commitments, give the value and the band. The vintage
    window widens in turn until the cohort is big enough, and the window used is reported.
    """
    from friction.backtest.baselines import strategy_index_series

    cfg = config.load("layer1")["peer"]
    nan = {POINT: np.nan, "tier": 3.0}
    if fid not in funds.index:
        return nan
    me: dict[Any, Any] = funds.loc[fid].to_dict()
    size = me.get("fund_size")
    if size is None or not np.isfinite(size) or size <= 0:
        return nan
    index = strategy_index_series(snap, str(me["strategy"]))
    now = float(index.iloc[-1]) if len(index) else float("nan")
    navs = snap.latest("fund_nav")
    age = _age(me, _info_time(snap, funds, navs))
    peers = funds[(funds["strategy"] == me["strategy"]) & (funds.index != fid)]
    ratios, gaps = [], []
    for pid, prow in peers.to_dict("index").items():
        n = navs[navs["fund_id"] == pid]
        if n.empty or not np.isfinite(prow.get("fund_size", np.nan)):
            continue
        ages = n["as_of"].map(lambda t, r=prow: _age(r, pd.Timestamp(t)))
        j = int(np.argmin(np.abs(ages.to_numpy(dtype=float) - age)))
        if abs(float(ages.iloc[j]) - age) > cfg["age_tolerance_years"]:
            continue
        rec = n.iloc[j].to_dict()
        then = cast(Any, index.asof(rec["as_of"])) if len(index) else float("nan")
        move = now / then if np.isfinite(now) and pd.notna(then) and then > 0 else 1.0
        ratios.append(float(rec["nav"]) / float(prow["fund_size"]) * move)
        gaps.append(abs(float(prow["vintage_year"]) - float(me["vintage_year"])))
    r_all, g_all = np.array(ratios), np.array(gaps)
    ratio, window = r_all[:0], float("nan")
    for w in [*cfg["vintage_windows"], None]:
        ratio = r_all if w is None else r_all[g_all <= w]
        window = float("inf") if w is None else float(w)
        if len(ratio) >= cfg["min_cohort"]:
            break
    if len(ratio) < cfg["min_cohort"]:
        return nan
    qs = np.quantile(ratio, list(Z))
    row = {QUANTILES[q]: float(v * size) for q, v in zip(Z, qs, strict=True)}
    row[POINT] = row["p50"]
    row["tier"] = 3.0
    row["cohort_window_years"] = window
    row["cohort_size"] = float(len(ratio))
    return row


def _index_loglik(
    obs: np.ndarray, drifts: np.ndarray, w: np.ndarray, q_var: float, r_var: float, init_sd: float
) -> float:
    """Gaussian log-likelihood of one fund's reported return index under the filter."""
    state = KF.initial(0.0, init_sd**2)
    o, ll = 0.0, 0.0
    for d, ret in zip(drifts, obs, strict=True):
        state = KF.predict(state, float(d), 0.0, q_var)
        o += float(ret)
        s = float(w @ state.cov @ w) + r_var
        e = o - float(w @ state.mean)
        ll += -0.5 * (np.log(2 * np.pi * s) + e * e / s)
        state, _ = KF.update(state, w, o, 0.0, r_var)
    return ll


def calibrate_noise(model: IndexFilter, snap: Snapshot) -> dict[str, tuple[float, float]]:
    """Per strategy, the NAV noise and the scale on quarterly shock variance that maximise
    the filter's likelihood of the reported returns known now (grid in config)."""
    from friction.layer1.factors import design
    from friction.layer1.returns import reported_returns

    grid = model.cfg["noise_grid"]
    betas = model.top.betas
    if betas is None:
        return {}
    funds = snap.latest("funds").set_index("fund_id")
    rr = reported_returns(snap)
    rr = rr.assign(strategy=rr["fund_id"].map(funds["strategy"]))
    out: dict[str, tuple[float, float]] = {}
    for strategy, g in rr.groupby("strategy"):
        series = []
        quarters = pd.DatetimeIndex(sorted(g["as_of"].unique()))
        d = design(snap, str(strategy), quarters)
        lag0 = [c for c in d.columns if c.endswith("_l0")]
        for fid, f in g.groupby("fund_id"):
            f = f.sort_values("as_of")
            if len(f) < 8:
                continue
            alpha, sens, sigma = betas.total(str(fid), str(strategy))
            x = d.reindex(pd.DatetimeIndex(f["as_of"]))
            drift = alpha + sum(
                b * x[f"{k}_l0"].fillna(0.0).to_numpy()
                for k, b in sens.items()
                if f"{k}_l0" in lag0
            )
            sig = sigma if np.isfinite(sigma) else model.cfg["default_quarterly_sigma"]
            series.append(
                (
                    np.log1p(f["ret"].clip(lower=-0.99).to_numpy()),
                    np.broadcast_to(drift, len(f)).astype(float),
                    sig,
                )
            )
        if len(series) < 2:
            continue
        w = model.obs_weights.get(str(strategy))
        if w is None:
            w = _weights(model.top.smoothing.get(str(strategy)))
        best, best_ll = None, -np.inf
        for r_sd in grid["nav_obs_sd"]:
            for q_scale in grid["q_scale"]:
                ll = sum(
                    _index_loglik(o, dr, w, q_scale * s * s, r_sd**2, model.cfg["initial_log_sd"])
                    for o, dr, s in series
                )
                if ll > best_ll:
                    best, best_ll = (float(r_sd), float(q_scale)), ll
        if best is not None:
            out[str(strategy)] = best
    return out
