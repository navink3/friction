"""Required-return models.

Every model predicts, for each stake, the annual return a buyer requires: a mean and a
standard deviation. Simplest first; each must beat the one before it out of sample:

- Fallback: the documented rule (docs/spec/layer2-fallback.md), used where trades are few.
- Ridge: the transparent baseline.
- Hierarchical Bayesian (NumPyro): strategy and vintage effects, slopes on the constrained
  features forced to the economically required sign, plus a Heckman inverse-Mills term.
- Boosted quantile challenger, once trades number in the thousands.
- Sign-constrained network, under the same gate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.preprocessing import StandardScaler

from friction import config
from friction.layer2.features import NUMERIC, SIGNS, STRATEGIES, design, monotone


def _Z_CAP() -> float:
    return float(config.load("layer2")["winsorise_z"])


def _clip(z: np.ndarray) -> np.ndarray:
    """Winsorise inside linear models. Standardised features are capped so a
    feature that barely varied in training cannot explode at prediction time."""
    return np.clip(np.asarray(z, dtype=float), -_Z_CAP(), _Z_CAP())


class Fallback:
    """r = g_s + gap_s + stress (docs/spec/layer2-fallback.md)."""

    name = "fallback"

    def __init__(self) -> None:
        self.cfg: dict[str, Any] = config.load("layer2")["fallback"]
        self.lpe_calm = float("nan")
        self.k_lpe = 0.0

    def fit(self, labels: pd.DataFrame, listed_history: pd.Series | None = None) -> Fallback:
        """Calibrate the listed-discount term by the spec's fixed formula, when data allows."""
        c = self.cfg
        if listed_history is not None and len(listed_history):
            idx = pd.DatetimeIndex(listed_history.index)
            calm = listed_history[
                (idx >= pd.Timestamp(c["lpe_calm_start"], tz="UTC"))
                & (idx <= pd.Timestamp(c["lpe_calm_end"], tz="UTC"))
            ]
            ref = listed_history[
                (idx >= pd.Timestamp(c["lpe_ref_start"], tz="UTC"))
                & (idx <= pd.Timestamp(c["lpe_ref_end"], tz="UTC"))
            ]
            if len(calm) and len(ref):
                self.lpe_calm = float(calm.median())
                gap = float(ref.mean()) - self.lpe_calm
                self.k_lpe = c["ref_stress"] / gap if gap > 0 else 0.0
        return self

    def predict(self, rows: pd.DataFrame, growth: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        gap = rows["strategy"].map(c["gap"]).astype(float).to_numpy()
        sd = rows["strategy"].map(c["sigma"]).astype(float).to_numpy()
        hy = rows["hy"].astype(float).fillna(c["hy_calm"]).to_numpy()
        stress = c["k_hy"] * np.maximum(hy - c["hy_calm"], 0.0)
        if np.isfinite(self.lpe_calm):
            lpe = rows["listed_discount"].astype(float).fillna(self.lpe_calm).to_numpy()
            stress = np.maximum(stress, self.k_lpe * np.maximum(lpe - self.lpe_calm, 0.0))
        return growth.to_numpy(dtype=float) + gap + stress, sd


class Ridge:
    name = "ridge"

    def fit(self, labels: pd.DataFrame) -> Ridge:
        x, self.medians = design(labels)
        self.columns = list(x.columns)
        self.scaler = StandardScaler().fit(x)
        y = labels["implied_return"].to_numpy()
        z = _clip(self.scaler.transform(x))
        self.model = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(z, y)
        self.sd = float(np.std(y - self.model.predict(z)))
        return self

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x, _ = design(rows, self.medians)
        mean = self.model.predict(_clip(self.scaler.transform(x[self.columns])))
        return mean, np.full(len(rows), self.sd)


def selection_model(sample: pd.DataFrame) -> LogisticRegression | None:
    """First Heckman step (Brown and Volckmann): does a fund-quarter trade at all? A logit
    stands in for the probit; its fitted index gives the inverse Mills ratio."""
    if sample["traded"].nunique() < 2:
        return None
    x = sample[["age", "log_size", "hy"]].fillna(sample[["age", "log_size", "hy"]].median())
    return LogisticRegression().fit(x, sample["traded"])


def inverse_mills(
    sel: LogisticRegression | None, rows: pd.DataFrame, medians: dict[Any, Any]
) -> np.ndarray:
    if sel is None:
        return np.zeros(len(rows))
    x = rows[["age", "log_size", "hy"]].astype(float).fillna(medians)
    p = np.clip(sel.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)
    z = stats.norm.ppf(p)
    return stats.norm.pdf(z) / p


class Hierarchical:
    """r = a[strategy] + v[vintage bucket] + Σ β x + λ·IMR + ε, with β ≥ 0 (times the
    required sign) on the constrained features; partial pooling across strategies."""

    name = "hierarchical"

    def __init__(self) -> None:
        self.cfg: dict[str, Any] = config.load("layer2")["hierarchical"]

    def fit(
        self,
        labels: pd.DataFrame,
        selection: pd.DataFrame | None = None,
        listed: pd.DataFrame | None = None,
    ) -> Hierarchical:
        """Fit on LP trades, optionally pooled with listed-vehicle rows (own intercept and
        noise for the listed market; slopes shared)."""
        lp = labels.assign(listed=0.0)
        if listed is not None and len(listed):
            labels = pd.concat([lp, listed.assign(listed=1.0)], ignore_index=True)
        else:
            labels = lp
        return self._fit(labels, selection)

    def _fit(self, labels: pd.DataFrame, selection: pd.DataFrame | None) -> Hierarchical:
        import jax
        import jax.numpy as jnp
        import numpyro
        import numpyro.distributions as dist
        from numpyro.infer import MCMC, NUTS

        x, self.medians = design(labels)
        self.cols = [c for c in NUMERIC if c in x.columns]
        self.mu, self.sd_x = x[self.cols].mean(), x[self.cols].std().replace(0, 1.0)
        xs = _clip(((x[self.cols] - self.mu) / self.sd_x).to_numpy())
        self.sel = selection_model(selection) if selection is not None else None
        self.sel_medians = labels[["age", "log_size", "hy"]].median().to_dict()
        imr = inverse_mills(self.sel, labels, self.sel_medians) * (
            1.0 - labels["listed"].to_numpy()
        )
        is_listed = labels["listed"].to_numpy(dtype=float)
        s_idx = labels["strategy"].map({s: i for i, s in enumerate(STRATEGIES)}).to_numpy()
        buckets = (labels["vintage"].fillna(labels["vintage"].median()) // 5).astype(int)
        self.bucket_codes = {b: i for i, b in enumerate(sorted(buckets.unique()))}
        b_idx = buckets.map(self.bucket_codes).to_numpy()
        signs = np.array([SIGNS.get(c, 0) for c in self.cols])
        y = labels["implied_return"].to_numpy()
        n_b = len(self.bucket_codes)
        prior = self.cfg

        def model(xs: Any, imr: Any, is_listed: Any, y: Any = None) -> None:
            a_mu = numpyro.sample("a_mu", dist.Normal(0.12, 0.10))
            a_sd = numpyro.sample("a_sd", dist.HalfNormal(prior["strategy_sd"]))
            a = numpyro.sample("a", dist.Normal(a_mu, a_sd).expand([len(STRATEGIES)]))
            v = numpyro.sample("v", dist.Normal(0.0, prior["vintage_sd"]).expand([n_b]))
            free = numpyro.sample("free", dist.Normal(0.0, prior["slope_sd"]).expand([len(signs)]))
            pos = numpyro.sample("pos", dist.HalfNormal(prior["slope_sd"]).expand([len(signs)]))
            beta = numpyro.deterministic("beta", jnp.where(signs != 0, signs * pos, free))
            lam = numpyro.sample("lam", dist.Normal(0.0, prior["slope_sd"]))
            sigma = numpyro.sample(
                "sigma", dist.HalfNormal(prior["sigma_sd"]).expand([len(STRATEGIES)])
            )
            m_listed = numpyro.sample("m_listed", dist.Normal(0.0, 0.10))
            s_listed = numpyro.sample("s_listed", dist.HalfNormal(prior["sigma_sd"]))
            pred = a[s_idx] + v[b_idx] + xs @ beta + lam * imr + m_listed * is_listed
            scale = jnp.where(is_listed > 0, s_listed, sigma[s_idx])
            numpyro.sample("y", dist.StudentT(prior["nu"], pred, scale), obs=y)

        mcmc = MCMC(
            NUTS(model),
            num_warmup=prior["warmup"],
            num_samples=prior["samples"],
            progress_bar=False,
        )
        mcmc.run(
            jax.random.PRNGKey(prior["seed"]),
            jnp.asarray(xs),
            jnp.asarray(imr),
            jnp.asarray(is_listed),
            jnp.asarray(y),
        )
        post = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
        self.post = post
        self.beta = post["beta"].mean(axis=0)
        return self

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x, _ = design(rows, self.medians)
        xs = _clip(((x[self.cols] - self.mu) / self.sd_x).to_numpy())
        s_idx = rows["strategy"].map({s: i for i, s in enumerate(STRATEGIES)}).to_numpy()
        buckets = rows["vintage"].astype(float).fillna(np.median(list(self.bucket_codes)) * 5) // 5
        b_idx = np.array([self.bucket_codes.get(int(b), 0) for b in buckets])
        imr = inverse_mills(self.sel, rows, self.sel_medians)
        p = self.post
        draws = (
            p["a"][:, s_idx]
            + p["v"][:, b_idx]
            + p["beta"] @ xs.T
            + p["lam"][:, None] * imr[None, :]
        )
        sigma = p["sigma"][:, s_idx]
        return draws.mean(axis=0), np.sqrt(draws.var(axis=0) + (sigma**2).mean(axis=0))


class Boosted:
    """Gradient-boosted quantile challenger with monotonic constraints (25th/50th/75th)."""

    name = "boosted"

    def fit(self, labels: pd.DataFrame) -> Boosted:
        from friction.ml.boosting import MonotoneQuantileBoost

        x, self.medians = design(labels)
        self.cols = list(x.columns)
        mono = monotone(self.cols)
        y = labels["implied_return"].to_numpy()
        self.q = {
            a: MonotoneQuantileBoost(alpha=a, monotone_constraints=mono).fit(x.to_numpy(), y)
            for a in (0.25, 0.5, 0.75)
        }
        return self

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x, _ = design(rows, self.medians)
        xv = x[self.cols].to_numpy()
        lo, mid, hi = (self.q[a].predict(xv) for a in (0.25, 0.5, 0.75))
        return mid, np.maximum((hi - lo) / 1.349, 1e-4)


class SignedNetwork:
    """Layer 2 network (D-07): r = free(x_other) + monotone(x_signed). The monotone branch
    uses non-negative weights and increasing activations, so the required return can only
    rise with the constrained features. Deep ensemble over seeds."""

    name = "network"

    def fit(
        self, labels: pd.DataFrame, seeds: int | None = None, listed: pd.DataFrame | None = None
    ) -> SignedNetwork:
        """Fit on LP trades. With `listed` rows, each member is first trained on the listed
        vehicles, with their own market indicator (a free input, so the listed market's level
        does not pass to LP prices), then fine-tuned on the LP trades."""
        import os

        os.environ.setdefault("KERAS_BACKEND", "tensorflow")
        import keras

        x, self.medians = design(labels)
        x["listed_vehicle"] = 0.0
        pre = listed is not None and len(listed) > 0
        if pre:
            assert listed is not None
            xl, _ = design(listed, self.medians)
            xl["listed_vehicle"] = 1.0
            x_all = pd.concat([xl, x], ignore_index=True)
        else:
            x_all = x
        self.signed = [c for c in x.columns if SIGNS.get(c, 0) != 0]
        self.free = [c for c in x.columns if c not in self.signed]
        self.mu, self.sd_x = x_all.mean(), x_all.std().replace(0, 1.0)

        def scaled(frame: pd.DataFrame) -> list[np.ndarray]:
            z = ((frame - self.mu) / self.sd_x).clip(-_Z_CAP(), _Z_CAP())
            return [z[self.free].to_numpy(), z[self.signed].to_numpy()]

        y = labels["implied_return"].to_numpy()
        self.y_mu, self.y_sd = float(y.mean()), float(y.std() + 1e-9)
        ys = (y - self.y_mu) / self.y_sd
        n = seeds or int(config.load("cutoffs")["reporting"]["network_ensemble_seeds"])
        self.members = []
        for seed in range(n):
            keras.utils.set_random_seed(seed)
            a = keras.Input((len(self.free),))
            b = keras.Input((len(self.signed),))
            fa = keras.layers.Dense(16, activation="relu")(a)
            fa = keras.layers.Dense(1)(fa)
            nn = keras.constraints.NonNeg()
            fb = keras.layers.Dense(8, activation="softplus", kernel_constraint=nn)(b)
            fb = keras.layers.Dense(1, kernel_constraint=nn)(fb)
            m = keras.Model([a, b], keras.layers.Add()([fa, fb]))
            m.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mae")
            if pre:
                assert listed is not None
                yl = (listed["implied_return"].to_numpy(dtype=float) - self.y_mu) / self.y_sd
                m.fit(
                    scaled(xl),
                    yl,
                    epochs=100,
                    batch_size=32,
                    validation_split=0.2,
                    verbose=0,
                    callbacks=[
                        keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
                    ],
                )
            m.fit(
                scaled(x),
                ys,
                epochs=200,
                batch_size=32,
                validation_split=0.2,
                verbose=0,
                callbacks=[keras.callbacks.EarlyStopping(patience=20, restore_best_weights=True)],
            )
            self.members.append(m)
        res = y - self.predict(labels)[0]
        self.sd = float(np.std(res))
        return self

    def predict(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x, _ = design(rows, self.medians)
        x["listed_vehicle"] = 0.0  # LP prices: the LP market, never the listed one
        xs = ((x - self.mu) / self.sd_x).clip(-_Z_CAP(), _Z_CAP())
        outs = [
            m.predict([xs[self.free].to_numpy(), xs[self.signed].to_numpy()], verbose=0).ravel()
            for m in self.members
        ]
        mean = np.mean(outs, axis=0) * self.y_sd + self.y_mu
        return mean, np.full(len(rows), getattr(self, "sd", 0.02))
