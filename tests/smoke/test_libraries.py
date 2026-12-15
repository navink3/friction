"""Every library the build relies on imports and completes a toy fit.

These are not model tests. They pin down that the environment works on this machine
before any model code depends on it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.smoke

RNG = np.random.default_rng(0)


def _linear_data(n: int = 300, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    x = RNG.normal(size=(n, k))
    y = x @ np.arange(1, k + 1) + RNG.normal(scale=0.5, size=n)
    return x, y


def test_scipy_brentq_and_numpy_financial() -> None:
    import numpy_financial as npf
    from scipy.optimize import brentq

    flows = np.array([-100.0, 30.0, 40.0, 50.0])
    irr = npf.irr(flows)
    root = brentq(lambda r: npf.npv(r, flows), -0.5, 1.0)
    assert abs(irr - root) < 1e-8


def test_statsmodels_hac_adf_markov_quantile_state_space() -> None:
    import statsmodels.api as sm
    from statsmodels.regression.quantile_regression import QuantReg
    from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
    from statsmodels.tsa.stattools import adfuller

    x, y = _linear_data()
    ols = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 2})
    assert np.allclose(ols.params[1:], [1, 2, 3], atol=0.2)

    assert adfuller(RNG.normal(size=200), result_object=True).pvalue < 0.05

    q = QuantReg(y, sm.add_constant(x)).fit(q=0.5)
    assert np.allclose(q.params[1:], [1, 2, 3], atol=0.3)

    regimes = np.r_[RNG.normal(0, 0.5, 150), RNG.normal(3, 0.5, 150)]
    mr = MarkovRegression(regimes, k_regimes=2).fit(disp=False)
    assert mr.smoothed_marginal_probabilities.shape == (300, 2)

    level = np.cumsum(RNG.normal(size=200)) + RNG.normal(scale=0.5, size=200)
    uc = sm.tsa.UnobservedComponents(level, level="llevel").fit(disp=False)
    assert np.isfinite(uc.llf)


def test_linearmodels_panel_clustered() -> None:
    from linearmodels.panel import PanelOLS

    entities, periods = 20, 12
    idx = pd.MultiIndex.from_product([range(entities), range(periods)], names=["fund", "t"])
    x = RNG.normal(size=entities * periods)
    effect = np.repeat(RNG.normal(size=entities), periods)
    y = 2.0 * x + effect + RNG.normal(scale=0.3, size=entities * periods)
    df = pd.DataFrame({"y": y, "x": x}, index=idx)
    res = PanelOLS(df["y"], df[["x"]], entity_effects=True).fit(
        cov_type="clustered", cluster_entity=True
    )
    assert abs(res.params["x"] - 2.0) < 0.1


def test_sklearn_ridge_tree_forest_calibration_and_smote() -> None:
    from imblearn.over_sampling import SMOTE
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.tree import DecisionTreeRegressor

    x, y = _linear_data()
    for model in (
        Ridge(alpha=1.0),
        DecisionTreeRegressor(max_depth=3),
        BaggingRegressor(n_estimators=5, random_state=0),
        RandomForestRegressor(n_estimators=10, random_state=0),
    ):
        assert model.fit(x, y).score(x, y) > 0.5

    labels = (x[:, 0] > 1.2).astype(int)
    xr, yr = SMOTE(random_state=0).fit_resample(x, labels)
    assert yr.mean() == pytest.approx(0.5)
    cal = CalibratedClassifierCV(LogisticRegression(), method="isotonic", cv=3).fit(xr, yr)
    assert cal.predict_proba(x).shape == (len(x), 2)


def test_one_openmp_runtime_shared_by_sklearn_and_lightgbm() -> None:
    """LightGBM uses scikit-learn's libomp (see Makefile, target sync); never two copies."""
    import lightgbm  # noqa: F401
    from sklearn.ensemble import HistGradientBoostingRegressor
    from threadpoolctl import threadpool_info

    x, y = _linear_data()
    HistGradientBoostingRegressor(max_iter=5).fit(x, y)
    openmp = {i["filepath"] for i in threadpool_info() if i["user_api"] == "openmp"}
    assert len(openmp) == 1, openmp


def test_lightgbm_monotone_quantile_and_shap() -> None:
    """Quantile boosting with constraints goes through MonotoneQuantileBoost (see its docstring)."""
    import shap

    from friction.ml.boosting import MonotoneQuantileBoost

    x, y = _linear_data()
    model = MonotoneQuantileBoost(alpha=0.5, monotone_constraints=[1, 1, 1], n_estimators=50)
    model.fit(x, y)
    grid = np.zeros((50, 3))
    grid[:, 0] = np.linspace(-3, 3, 50)
    assert np.all(np.diff(model.predict(grid)) >= 0)

    values = shap.TreeExplainer(model.booster_.booster_).shap_values(x[:10])
    assert values.shape == (10, 3)


def test_mapie_split_conformal() -> None:
    from mapie.regression import SplitConformalRegressor
    from sklearn.linear_model import LinearRegression

    x, y = _linear_data(n=900)
    scr = SplitConformalRegressor(LinearRegression(), confidence_level=0.8, prefit=False)
    scr.fit(x[:300], y[:300]).conformalize(x[300:600], y[300:600])
    _, bounds = scr.predict_interval(x[600:])
    covered = (y[600:] >= bounds[:, 0, 0]) & (y[600:] <= bounds[:, 1, 0])
    assert 0.7 < covered.mean() < 0.9


def test_numpyro_hierarchical_nuts() -> None:
    import jax
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS

    groups = np.repeat(np.arange(4), 10)
    obs = RNG.normal(loc=np.array([0.0, 1.0, 2.0, 3.0])[groups], scale=0.5)

    def model(g: np.ndarray, y: np.ndarray | None = None) -> None:
        mu = numpyro.sample("mu", dist.Normal(0, 5))
        tau = numpyro.sample("tau", dist.HalfNormal(2))
        with numpyro.plate("group", 4):
            theta = numpyro.sample("theta", dist.Normal(mu, tau))
        sigma = numpyro.sample("sigma", dist.HalfNormal(1))
        numpyro.sample("y", dist.Normal(theta[g], sigma), obs=y)

    mcmc = MCMC(NUTS(model), num_warmup=200, num_samples=200, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0), groups, obs)
    theta = mcmc.get_samples()["theta"].mean(axis=0)
    assert np.allclose(np.asarray(theta), [0, 1, 2, 3], atol=0.6)


def test_keras_tensorflow_alongside_jax() -> None:
    """TensorFlow-backed Keras and JAX (used by NumPyro) load in one process."""
    import jax.numpy as jnp
    import keras

    assert keras.backend.backend() == "tensorflow"
    keras.utils.set_random_seed(0)
    x, y = _linear_data()
    model = keras.Sequential(
        [keras.Input((3,)), keras.layers.Dense(8, activation="relu"), keras.layers.Dense(1)]
    )
    model.compile(optimizer="adam", loss="mae")
    history = model.fit(x, y, epochs=20, batch_size=32, verbose=0)
    assert history.history["loss"][-1] < history.history["loss"][0]
    assert float(jnp.sum(jnp.ones(3))) == 3.0


def test_pandera_schema() -> None:
    import pandera.pandas as pa

    schema = pa.DataFrameSchema({"nav": pa.Column(float, pa.Check.ge(0))})
    schema.validate(pd.DataFrame({"nav": [1.0, 2.0]}))
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(pd.DataFrame({"nav": [-1.0]}))
