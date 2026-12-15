"""Top-down factor model.

Unsmoothed quarterly log returns are regressed on current and lagged public factors. Three
estimators, simplest first; each must beat the one before it out of sample to be used:

1. Dimson regression per fund with HAC standard errors (funds with too few quarters take
   their strategy's pooled estimate).
2. Panel regression per strategy with fund fixed effects and clustered errors: one set of
   betas per strategy.
3. Hierarchical Bayesian regression (NumPyro): fund betas shrink toward their strategy mean
   plus a vintage-group offset.

Every estimator returns `Betas`: per fund, an intercept, a coefficient per factor lag, and
the residual volatility. The nowcast applies the *sum* of a factor's lagged coefficients
to a move the moment it happens: the lags describe how slowly NAVs report, not how slowly
value changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import statsmodels.api as sm

from friction import config

Estimator = Literal["dimson", "panel", "hierarchical"]
MIN_DOF = 8  # distinct quarters beyond the number of coefficients before a strategy is fitted


@dataclass
class Betas:
    """Fitted exposures. `coef` rows are funds, columns `<factor>_l<lag>`."""

    estimator: str
    alpha: pd.Series  # per-quarter intercept, by fund
    coef: pd.DataFrame
    sigma: pd.Series  # residual quarterly volatility, by fund
    strategy: pd.Series  # by fund
    strategy_coef: dict[str, pd.Series] = field(default_factory=dict)
    strategy_alpha: dict[str, float] = field(default_factory=dict)
    strategy_sigma: dict[str, float] = field(default_factory=dict)

    def total(self, fund_id: str, strategy: str) -> tuple[float, dict[str, float], float]:
        """(alpha, full sensitivity per factor, sigma) for a fund, falling back to its
        strategy when the fund was not fitted."""
        if fund_id in self.coef.index:
            row = self.coef.loc[fund_id].dropna()
            a, s = float(self.alpha[fund_id]), float(self.sigma[fund_id])
        elif strategy in self.strategy_coef:
            row = self.strategy_coef[strategy]
            a, s = self.strategy_alpha[strategy], self.strategy_sigma[strategy]
        else:
            return 0.0, {}, float("nan")
        sums: dict[str, float] = {}
        for col, v in row.items():
            factor = str(col).rsplit("_l", 1)[0]
            sums[factor] = sums.get(factor, 0.0) + float(cast(float, v))
        return a, sums, s


def _panel(
    returns: pd.DataFrame, designs: dict[str, pd.DataFrame], strategy: pd.Series
) -> dict[str, pd.DataFrame]:
    """Per strategy: fund_id, as_of, y (log unsmoothed return) and factor columns."""
    out = {}
    r = returns.dropna(subset=["ret_unsmoothed"]).copy()
    r = r[r["ret_unsmoothed"] > -0.99]
    r["y"] = np.log1p(r["ret_unsmoothed"])
    r["strategy"] = r["fund_id"].map(strategy)
    for s, g in r.groupby("strategy"):
        d = designs.get(str(s))
        if d is None:
            continue
        joined = g.merge(d, left_on="as_of", right_index=True, how="inner").dropna(
            subset=list(d.columns)
        )
        if len(joined):
            out[str(s)] = joined
    return out


def _full_rank(x: np.ndarray) -> bool:
    """True when a constant plus the columns of `x` can all be estimated."""
    xc = np.column_stack([np.ones(len(x)), x])
    return len(xc) >= xc.shape[1] and int(np.linalg.matrix_rank(xc)) == xc.shape[1]


def _identified(df: pd.DataFrame, cols: list[str]) -> bool:
    """Whether a strategy's pooled factor regression is identified.

    Factor columns vary only by date, so pooling many funds adds rows but not rank: the
    regression needs `MIN_DOF` distinct quarters beyond its coefficients, not rows, and a
    design whose columns are collinear (a factor flat over the window) is skipped.
    """
    if df["as_of"].nunique() < len(cols) + 1 + MIN_DOF:
        return False
    return _full_rank(df[cols].drop_duplicates().to_numpy())


def _pooled(df: pd.DataFrame, cols: list[str]) -> tuple[float, pd.Series, float]:
    res = sm.OLS(df["y"].to_numpy(), sm.add_constant(df[cols].to_numpy(), has_constant="add")).fit()
    return float(res.params[0]), pd.Series(res.params[1:], index=cols), float(np.sqrt(res.scale))


def fit_dimson(
    returns: pd.DataFrame, designs: dict[str, pd.DataFrame], strategy: pd.Series
) -> Betas:
    cfg = config.load("layer1")["factor_model"]
    alphas, coefs, sigmas, strat = {}, {}, {}, {}
    s_coef, s_alpha, s_sigma = {}, {}, {}
    for s, df in _panel(returns, designs, strategy).items():
        cols = [c for c in designs[s].columns]
        if not _identified(df, cols):
            continue
        s_alpha[s], s_coef[s], s_sigma[s] = _pooled(df, cols)
        for fid, g in df.groupby("fund_id"):
            if len(g) < cfg["min_obs_per_fund"] or not _full_rank(g[cols].to_numpy()):
                continue
            res = sm.OLS(
                g["y"].to_numpy(), sm.add_constant(g[cols].to_numpy(), has_constant="add")
            ).fit(cov_type="HAC", cov_kwds={"maxlags": cfg["hac_maxlags"]})
            alphas[fid] = float(res.params[0])
            coefs[fid] = pd.Series(res.params[1:], index=cols)
            sigmas[fid] = float(np.sqrt(res.scale))
            strat[fid] = s
    return Betas(
        "dimson",
        pd.Series(alphas, dtype=float),
        pd.DataFrame(coefs).T,
        pd.Series(sigmas, dtype=float),
        pd.Series(strat, dtype=object),
        s_coef,
        s_alpha,
        s_sigma,
    )


def fit_panel(
    returns: pd.DataFrame, designs: dict[str, pd.DataFrame], strategy: pd.Series
) -> Betas:
    from linearmodels.panel import PanelOLS

    alphas, coefs, sigmas, strat = {}, {}, {}, {}
    s_coef, s_alpha, s_sigma = {}, {}, {}
    for s, df in _panel(returns, designs, strategy).items():
        cols = list(designs[s].columns)
        if not _identified(df, cols):
            continue
        data = df.set_index(["fund_id", "as_of"])
        if data.index.get_level_values(0).nunique() < 2:
            s_alpha[s], s_coef[s], s_sigma[s] = _pooled(df, cols)
            continue
        res = PanelOLS(data["y"], data[cols], entity_effects=True).fit(
            cov_type="clustered", cluster_entity=True
        )
        beta = pd.Series(np.asarray(res.params), index=cols)
        effects = res.estimated_effects.groupby(level=0).mean().iloc[:, 0]
        resid_sd = float(np.sqrt(res.resids.var()))
        s_coef[s], s_alpha[s], s_sigma[s] = beta, float(effects.mean()), resid_sd
        for fid in data.index.get_level_values(0).unique():
            alphas[fid] = float(effects.get(fid, effects.mean()))
            coefs[fid] = beta
            sigmas[fid] = resid_sd
            strat[fid] = s
    return Betas(
        "panel",
        pd.Series(alphas, dtype=float),
        pd.DataFrame(coefs).T,
        pd.Series(sigmas, dtype=float),
        pd.Series(strat, dtype=object),
        s_coef,
        s_alpha,
        s_sigma,
    )


def _beta_model(
    n_f: int, n_k: int, n_b: int, f_idx: np.ndarray, b_codes: np.ndarray, cfg: dict[str, Any]
) -> Any:
    """NumPyro model: fund betas ~ Normal(strategy mean + vintage offset, tau)."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    def model(x: Any, y: Any = None) -> None:
        mu = numpyro.sample("mu", dist.Normal(0.0, cfg["prior_beta_sd"]).expand([n_k]))
        tau = numpyro.sample("tau", dist.HalfNormal(cfg["prior_tau_sd"]).expand([n_k]))
        if n_b > 1:
            v = numpyro.sample("vintage", dist.Normal(0.0, 0.25).expand([n_b, n_k]))
            centre = mu + v[jnp.asarray(b_codes)]
        else:
            centre = jnp.broadcast_to(mu, (n_f, n_k))
        z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([n_f, n_k]))
        beta = numpyro.deterministic("beta", centre + tau * z)
        a_mu = numpyro.sample("a_mu", dist.Normal(0.0, 0.05))
        a_sd = numpyro.sample("a_sd", dist.HalfNormal(0.03))
        a = numpyro.sample("a", dist.Normal(a_mu, a_sd).expand([n_f]))
        sigma = numpyro.sample("sigma", dist.HalfNormal(cfg["prior_sigma_sd"]).expand([n_f]))
        pred = a[f_idx] + jnp.sum(x * beta[f_idx], axis=1)
        numpyro.sample("y", dist.Normal(pred, sigma[f_idx]), obs=y)

    return model


def fit_hierarchical(
    returns: pd.DataFrame, designs: dict[str, pd.DataFrame], strategy: pd.Series, vintage: pd.Series
) -> Betas:
    """Fund betas ~ Normal(strategy mean + vintage-bucket offset, tau), per strategy."""
    import jax
    import jax.numpy as jnp
    from numpyro.infer import MCMC, NUTS

    cfg: dict[str, Any] = config.load("layer1")["factor_model"]["hierarchical"]
    alphas, coefs, sigmas, strat = {}, {}, {}, {}
    s_coef, s_alpha, s_sigma = {}, {}, {}
    for s, df in _panel(returns, designs, strategy).items():
        cols = list(designs[s].columns)
        if len(df) < len(cols) + MIN_DOF:
            continue
        funds = sorted(df["fund_id"].unique())
        f_idx = df["fund_id"].map({f: i for i, f in enumerate(funds)}).to_numpy()
        buckets = vintage.reindex(funds).fillna(vintage.median()) // cfg["vintage_bucket_years"]
        b_codes, b_uniques = pd.factorize(buckets)
        x = jnp.asarray(df[cols].to_numpy())
        y = jnp.asarray(df["y"].to_numpy())
        n_f, n_k, n_b = len(funds), len(cols), len(b_uniques)

        model = _beta_model(n_f, n_k, n_b, f_idx, b_codes, cfg)

        mcmc = MCMC(
            NUTS(model),
            num_warmup=cfg["warmup"],
            num_samples=cfg["samples"],
            num_chains=cfg["chains"],
            progress_bar=False,
        )
        mcmc.run(jax.random.PRNGKey(cfg["seed"]), x, y)
        post = mcmc.get_samples()
        beta = np.asarray(post["beta"]).mean(axis=0)
        a = np.asarray(post["a"]).mean(axis=0)
        sig = np.asarray(post["sigma"]).mean(axis=0)
        s_coef[s] = pd.Series(np.asarray(post["mu"]).mean(axis=0), index=cols)
        s_alpha[s] = float(np.asarray(post["a_mu"]).mean())
        s_sigma[s] = float(np.median(sig))
        for i, fid in enumerate(funds):
            alphas[fid], sigmas[fid], strat[fid] = float(a[i]), float(sig[i]), s
            coefs[fid] = pd.Series(beta[i], index=cols)
    return Betas(
        "hierarchical",
        pd.Series(alphas, dtype=float),
        pd.DataFrame(coefs).T,
        pd.Series(sigmas, dtype=float),
        pd.Series(strat, dtype=object),
        s_coef,
        s_alpha,
        s_sigma,
    )
