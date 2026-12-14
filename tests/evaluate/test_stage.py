"""The evaluation stage collects every diagnostic p-value,
lists the eligible challengers, turns a section the data cannot support into "not
testable", draws the error curves, and renders a report that says what could not be
tested."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from pe_model.evaluate import stage as S
from pe_model.evaluate.render import not_testable, render


def _thin() -> dict[str, Any]:
    return {
        "scored_window": "validation",
        "known_at": "2023-04-01 00:00:00+00:00",
        "windows": {"validation_start": "a", "test_start": "b", "lock": "2023-04-01"},
        "truth": "reported_nav",
        "fund_model": {"decisions": {"not_testable": "no validation events"}},
        "fund_benchmark": {"not_testable": "no validation event valued by every model"},
        "factor_model": {"not_testable": "no training returns"},
        "company_models": {"not_testable": "no company or property table"},
        "layer2": {"not_testable": "no labelled trades", "n": 0},
        "classifiers": {
            "write_off": {"not_testable": "no holdings"},
            "fund_trades": {"not_testable": "no secondary trades"},
        },
        "multiple_testing": {"alpha": 0.05, "n": 0, "rejected": 0, "tests": []},
        "replication": {"not_testable": "no validation event valued by every model"},
        "layer2_features": {"not_testable": "no labelled trades"},
        "sensitivity": {"not_testable": "no fund with a reported NAV"},
        "plots": [],
        "eligible": [],
    }


def test_a_report_on_thin_data_says_what_could_not_be_tested() -> None:
    text = render(_thin(), "Model evaluation")
    assert "None: every frozen choice stands." in text
    assert "| classifiers/fund_trades | no secondary trades |" in text
    assert "| company_models | no company or property table |" in text
    assert "| sensitivity | no fund with a reported NAV |" in text
    for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8."):
        assert heading in text
    assert "## 9. Plots" not in text  # nothing could be drawn


def test_an_evaluation_written_before_phase_2c_still_renders() -> None:
    ev = _thin()
    for key in ("replication", "layer2_features", "sensitivity", "plots"):
        del ev[key]
    text = render(ev, "Model evaluation")
    assert "## 7." in text and "## 8." not in text and "## 9." not in text


def test_not_testable_paths() -> None:
    found = dict(not_testable({"a": {"b": {"not_testable": "x"}, "c": {"d": 1}}}))
    assert found == {"a/b": "x"}


def test_every_diagnostic_p_value_is_holm_adjusted_together() -> None:
    ev = {
        "factor_model": {
            "buyout": {
                "diagnostics": {
                    "jarque_bera": {"p": 0.01, "stat": 1.0},
                    "ljung_box": {"p": 0.04},
                    "stationarity": {"return": {"adf": {"p": 0.2}, "kpss": {"p": float("nan")}}},
                }
            }
        },
        "fund_model": {"decisions": {"band": {"overall": {"kupiec": {"p": 0.001}}}}},
        "fund_benchmark": {"against B2": {"p": 0.0001}},  # a comparison, not a diagnostic
    }
    r = S.multiple_testing(ev)
    assert r["n"] == 4
    tests = {t["test"]: t for t in r["tests"]}
    assert set(tests) == {
        "factor_model/buyout/diagnostics/jarque_bera",
        "factor_model/buyout/diagnostics/ljung_box",
        "factor_model/buyout/diagnostics/stationarity/return/adf",
        "fund_model/decisions/band/overall/kupiec",
    }
    # Holm: sorted 0.001, 0.01, 0.04, 0.2 times 4, 3, 2, 1, made monotone
    assert tests["fund_model/decisions/band/overall/kupiec"]["p_holm"] == pytest.approx(0.004)
    assert tests["factor_model/buyout/diagnostics/jarque_bera"]["p_holm"] == pytest.approx(0.03)
    assert tests["factor_model/buyout/diagnostics/ljung_box"]["p_holm"] == pytest.approx(0.08)
    assert r["rejected"] == 2


def test_eligible_lists_classifiers_and_tuned_settings() -> None:
    ev = {
        "classifiers": {
            "exit": {"eligible": True, "chosen": "forest"},
            "write_off": {"eligible": False, "chosen": "logit"},
            "down_round": {"not_testable": "52 rows"},
        },
        "company_models": {
            "multiples": {
                "search": {
                    "rungs": {
                        "tree": {"eligible": True, "tuned": {"min_samples_leaf": 50}},
                        "forest": {"eligible": False, "tuned": {}},
                    }
                }
            }
        },
    }
    assert S.eligible(ev) == [
        {"kind": "classifier", "name": "exit", "what": "forest"},
        {"kind": "tuned setting", "name": "multiples.tree", "what": "{'min_samples_leaf': 50}"},
    ]


def test_a_section_that_cannot_run_is_not_testable() -> None:
    def broken() -> Any:
        raise KeyError("credit_positions")

    r = S._guard("classifiers", broken, lambda _: None)
    assert r == {"not_testable": "KeyError: 'credit_positions'"}


def test_a_programming_error_is_not_hidden() -> None:
    def broken() -> Any:
        raise TypeError("bug")

    with pytest.raises(TypeError):
        S._guard("classifiers", broken, lambda _: None)


def test_the_output_is_plain_json() -> None:
    node = {
        1: np.float64(0.5),
        "t": pd.Timestamp("2020-01-01", tz="UTC"),
        "a": np.array([1, 2]).tolist(),
        "nan": float("nan"),
        "frame": pd.DataFrame({"x": [1]}, index=["r"]),
    }
    out = S._plain(node)
    text = json.dumps(out)
    back = json.loads(text)
    assert back["1"] == 0.5 and back["t"].startswith("2020-01-01")
    assert back["frame"] == {"r": {"x": 1}}
    assert math.isnan(back["nan"])


def test_the_test_window_report_offers_nothing_for_adoption() -> None:
    ev = _thin()
    ev["scored_window"] = "test"
    ev["eligible"] = [{"kind": "classifier", "name": "exit", "what": "forest"}]
    text = render(ev, "Model evaluation (test window)")
    assert "eligible for adoption" not in text
    assert "nothing is adopted from it" in text
    assert "| classifier | exit | forest |" in text


def _events() -> pd.DataFrame:
    """Four validation events and one training event. Relative errors on validation:
    the model 0%, 9.5%, 19%, 60%; B2 4%, 9.5%, 39%, 48%; B1 49% throughout."""
    return pd.DataFrame(
        {
            "fund_id": ["a", "b", "a", "b", "a"],
            "as_of": pd.to_datetime(
                ["2021-03-31", "2021-03-31", "2021-06-30", "2021-06-30", "2019-03-31"], utc=True
            ),
            "segment": ["validation"] * 4 + ["train"],
            "truth": [100.0, 200.0, 100.0, 50.0, 100.0],
            "point": [100.0, 219.0, 81.0, 80.0, 500.0],
            "B2.point": [104.0, 181.0, 139.0, 74.0, 500.0],
            "B1.point": [149.0, 102.0, 51.0, 25.5, 500.0],
        }
    )


def test_the_error_curves_by_hand() -> None:
    c = S.fund_curves(_events(), "validation")
    assert c["n"] == 4
    at = {t: i for i, t in enumerate(c["thresholds"])}
    model, b2, b1 = (c["within"][m] for m in ("emitted model", "B2", "B1"))
    assert [model[at[t]] for t in (0.0, 0.05, 0.10, 0.20, 0.50)] == [0.25, 0.25, 0.5, 0.75, 0.75]
    assert [b2[at[t]] for t in (0.0, 0.05, 0.10, 0.40, 0.50)] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert b1[at[0.48]] == 0.0 and b1[at[0.50]] == 1.0
    # March: (0.04 - 0) + (0.095 - 0.095); June: (0.39 - 0.19) + (0.48 - 0.60)
    saved = c["saved_against_B2"]
    assert saved["dates"] == ["2021-03-31", "2021-06-30"]
    assert saved["cumulative"] == pytest.approx([0.04, 0.12])


def test_the_error_curves_use_only_events_every_model_valued() -> None:
    f = _events()
    f.loc[0, "B1.point"] = np.nan
    f.loc[1, "truth"] = 0.0
    assert S.fund_curves(f, "validation")["n"] == 2
    assert S.fund_curves(f, "test") == {"not_testable": "no test event valued by every model"}


def test_eligible_lists_the_phase_2c_challengers() -> None:
    ev = {
        "company_models": {
            "multiples": {
                "challengers": {
                    "frozen": {"chosen": "ols"},
                    "full_features": {"eligible": True, "chosen": "ridge"},
                    "ev_ebitda": {"eligible": True, "chosen": "lasso"},
                    "quantile_levels": {
                        "rungs": {"ridge": {"eligible": True}, "network": {"eligible": False}}
                    },
                }
            },
            "cap_rate": {
                "challengers": {
                    "full_features": {"not_testable": "x"},
                    "quantile_levels": {"not_testable": "x"},
                }
            },
        },
        "layer2_features": {
            "models": {"ridge": {"eligible": True}, "boosted": {"eligible": False}}
        },
    }
    assert S.eligible(ev) == [
        {
            "kind": "feature list",
            "name": "multiples",
            "what": "the full company feature list (ridge rung)",
        },
        {
            "kind": "target",
            "name": "multiples",
            "what": "EV/EBITDA for profitable companies (lasso rung)",
        },
        {
            "kind": "scaling",
            "name": "multiples.ridge",
            "what": "level features quantile-transformed",
        },
        {
            "kind": "feature list",
            "name": "layer2.ridge",
            "what": "further required-return features",
        },
    ]


def _verdict(frozen: float, challenger: float, n: int = 87) -> dict[str, Any]:
    return {
        "n": n,
        "mae_frozen": frozen,
        "mae_challenger": challenger,
        "challenger_beats_frozen": {"beats": challenger < 0.9 * frozen},
    }


def test_the_phase_2c_sections_render() -> None:
    ev = _thin()
    ev["company_models"] = {
        "multiples": {
            "in_out": {"not_testable": "the ladder itself is not the subject here"},
            "challengers": {
                "frozen": {"chosen": "ols"},
                "full_features": {
                    "chosen": "ridge",
                    "cross_validated": _verdict(0.21, 0.19, 715),
                    "validation": _verdict(0.286, 0.125),
                    "eligible": True,
                    "share_present": {"leverage": 0.9, "recurring_share": 0.2},
                },
                "ev_ebitda": {"not_testable": "120 profitable rows; 200 are needed"},
                "quantile_levels": {
                    "levels": ["log_revenue", "y10"],
                    "rungs": {
                        "ridge": {
                            "cross_validated": _verdict(0.20, 0.20, 715),
                            "validation": _verdict(0.28, 0.29),
                            "eligible": False,
                        }
                    },
                },
            },
        }
    }
    ev["layer2"] = {
        "n_train": 52,
        "n_validation": 22,
        "models": {
            "ridge": {
                "in_sample": {"mae": 0.02},
                "validation": {"mae": 0.031},
                "gap": 0.011,
                "overfit": False,
            }
        },
    }
    ev["layer2_features"] = {
        "n_train": 52,
        "n_validation": 22,
        "share_present": {"concentration": 0.5, "manager_tvpi": 1.0},
        "models": {"ridge": {"validation": _verdict(0.031, 0.034, 22), "eligible": False}},
        "eligible": False,
    }
    ev["replication"] = {
        "n": 0,
        "events": 12,
        "models": {},
        "not_testable": "no validation event valued by every model",
        "exposures": {},
    }
    ev["sensitivity"] = {
        "buyout": {
            "funds": 9.0,
            "age": 6.5,
            "unfunded_share": 0.12,
            "fund_life": 12.0,
            "growth": 0.11,
            "required_returns": [0.08, 0.12, 0.16],
            "life_shifts_years": [-1.0, 0.0, 1.0],
            "price_pct_fv": [[112.0, 108.0, 105.0], [101.0, 100.0, 99.0], [92.0, 88.0, 85.0]],
            "per_point_of_return": -2.5,
            "per_year_of_delay": -1.0,
            "middle_return": 0.12,
        }
    }
    ev["plots"] = [{"file": "model-evaluation-plots/sensitivity.png", "caption": "A caption."}]
    ev["eligible"] = S.eligible(ev)
    text = render(ev, "Model evaluation")
    assert "| feature list | multiples | the full company feature list (ridge rung) |" in text
    assert "| full company feature list (ridge rung) | 0.210 | 0.190 | 0.286 | 0.125 |" in text
    assert "EV/EBITDA, profitable rows: not testable (120 profitable rows; 200 are needed)." in text
    assert "| ridge, levels quantile-transformed | 0.200 | 0.200 | 0.280 | 0.290 |" in text
    assert "Added features present on under half the training rows: recurring_share" in text
    assert "| ridge | 0.031 | 0.034 | 22 |" in text
    assert "## 8. Sensitivity of price to required return and exit timing (D-43)" in text
    assert "| 12% | 101.0 | 100.0 | 99.0 |" in text
    assert "| required return | exits -1y | as projected | exits +1y |" in text
    assert "![A caption.](model-evaluation-plots/sensitivity.png)" in text


def test_write_draws_the_plots_beside_the_report(tmp_path: Any) -> None:
    ev = _thin()
    ev["sensitivity"] = {
        "buyout": {
            "funds": 9.0,
            "age": 6.5,
            "unfunded_share": 0.12,
            "fund_life": 12.0,
            "growth": 0.11,
            "required_returns": [0.08, 0.12],
            "life_shifts_years": [0.0, 1.0],
            "price_pct_fv": [[108.0, 105.0], [100.0, 99.0]],
            "per_point_of_return": -2.0,
            "per_year_of_delay": -2.0,
            "middle_return": 0.12,
        }
    }
    del ev["plots"]
    path = S.write(ev, tmp_path, "model-evaluation", "Model evaluation")
    assert (tmp_path / "model-evaluation-plots" / "sensitivity.png").exists()
    saved = json.loads((tmp_path / "model-evaluation.json").read_text())
    assert [p["file"] for p in saved["plots"]] == ["model-evaluation-plots/sensitivity.png"]
    assert "![" in path.read_text()
