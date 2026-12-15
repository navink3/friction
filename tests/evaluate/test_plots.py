"""D-43: every plot is drawn from the evaluation alone, a section that could
not be tested draws nothing, and two draws of the same evaluation write identical files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from friction.evaluate import plots as P

PNG = b"\x89PNG\r\n\x1a\n"


def _group(inside: int, n: int) -> dict[str, Any]:
    return {"n": n, "inside": inside, "share_inside": inside / n}


def _rung(inside: float, folds: float) -> dict[str, Any]:
    return {"in_sample": {"mae": inside}, "cross_validated": {"mae": folds}}


def _ev() -> dict[str, Any]:
    thresholds = [round(0.01 * i, 2) for i in range(51)]
    return {
        "scored_window": "validation",
        "fund_model": {
            "decisions": {
                "band": {
                    "expected": {"inside": 0.8},
                    "overall": _group(79, 100),
                    "groups": {
                        "strategy": {"buyout": _group(41, 50), "private_credit": _group(38, 50)},
                        "tier": {"1": _group(30, 40), "3": _group(49, 60)},
                        "period": {"calm": _group(70, 85), "stress 2022": _group(9, 15)},
                    },
                }
            },
            "curves": {
                "n": 100,
                "thresholds": thresholds,
                "within": {
                    "emitted model": [min(1.0, 3.0 * t) for t in thresholds],
                    "B2": [min(1.0, 2.5 * t) for t in thresholds],
                    "B1": [min(1.0, 2.0 * t) for t in thresholds],
                },
                "saved_against_B2": {
                    "dates": ["2021-03-31", "2021-06-30", "2021-09-30"],
                    "cumulative": [0.10, 0.05, 0.30],
                },
            },
        },
        "company_models": {
            "multiples": {
                "in_out": {
                    "rungs": {
                        "median_rule": _rung(0.30, 0.31),
                        "ols": _rung(0.25, 0.27),
                        "forest": _rung(0.10, 0.26),
                    }
                }
            },
            "cap_rate": {"not_testable": "no property table"},
        },
        "classifiers": {
            "write_off": {
                "chosen": "logit",
                "models": {
                    "logit": {
                        "calibration": {
                            "bins": [
                                {"mean_prob": 0.01, "observed": 0.00},
                                {"mean_prob": 0.05, "observed": 0.07},
                                {"mean_prob": 0.20, "observed": 0.18},
                            ]
                        }
                    }
                },
            },
            "exit": {"not_testable": "no realisations"},
        },
        "sensitivity": {
            "buyout": {
                "required_returns": [0.08, 0.12, 0.16],
                "life_shifts_years": [-1, 0, 1],
                "price_pct_fv": [[112.0, 108.0, 105.0], [101.0, 100.0, 99.0], [92.0, 88.0, 85.0]],
            },
        },
    }


def test_every_plot_is_drawn_and_listed_relative_to_the_report(tmp_path: Path) -> None:
    out = P.draw(_ev(), tmp_path / "model-evaluation-plots")
    assert [p["file"] for p in out] == [f"model-evaluation-plots/{name}" for name in P.PLOTS]
    for p in out:
        data = (tmp_path / p["file"]).read_bytes()
        assert data.startswith(PNG) and len(data) > 5_000
        assert p["caption"].endswith(".")


def test_two_draws_write_identical_files(tmp_path: Path) -> None:
    P.draw(_ev(), tmp_path / "a")
    P.draw(_ev(), tmp_path / "b")
    for name in P.PLOTS:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()


def test_the_files_carry_no_version_or_time_stamp(tmp_path: Path) -> None:
    from PIL import Image

    P.draw(_ev(), tmp_path / "p")
    for name in P.PLOTS:
        with Image.open(tmp_path / "p" / name) as image:
            assert not {"Software", "Creation Time"} & set(image.info)


def test_a_section_that_was_not_testable_draws_nothing(tmp_path: Path) -> None:
    ev = _ev()
    ev["fund_model"]["curves"] = {"not_testable": "no validation event valued by every model"}
    ev["sensitivity"] = {"not_testable": "no fund with a reported NAV"}
    ev["classifiers"] = {"write_off": {"not_testable": "no holdings"}}
    out = P.draw(ev, tmp_path / "p")
    assert [Path(p["file"]).name for p in out] == ["coverage.png", "in-and-out-of-sample.png"]
    assert sorted(f.name for f in (tmp_path / "p").iterdir()) == [
        "coverage.png",
        "in-and-out-of-sample.png",
    ]


def test_an_evaluation_with_nothing_to_plot(tmp_path: Path) -> None:
    ev = {
        "scored_window": "validation",
        "fund_model": {"decisions": {"not_testable": "no validation events"}},
        "company_models": {"not_testable": "no company or property table"},
        "classifiers": {"write_off": {"not_testable": "no holdings"}},
    }
    assert P.draw(ev, tmp_path / "p") == []


def test_error_curves_without_b2(tmp_path: Path) -> None:
    ev = _ev()
    del ev["fund_model"]["curves"]["saved_against_B2"]
    del ev["fund_model"]["curves"]["within"]["B2"]
    assert P.error_curves(ev, tmp_path / "e.png") is not None
