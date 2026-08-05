"""The bake-off must score the pipeline that ships, not a variant of it.

Before this, ANCHOR_MODELS was iterated wholesale, so the bake-off fitted a Ridge
model for fracture_strain_pct while the predictor derived it -- meaning the reported
end-to-end curve error described a configuration no user could get.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.curve_bakeoff import (
    ANCHOR_MODELS,
    FITTED_ANCHORS,
    _anchors_for_row,
)


class TestFittedAnchors:
    def test_only_the_three_regressed_anchors_are_fitted(self):
        assert FITTED_ANCHORS == ("yield_MPa", "uts_MPa", "uniform_strain_pct")

    def test_derived_anchors_are_declared_but_not_fitted(self):
        """Both appear in ANCHOR_MODELS only where it documents the full anchor set."""
        assert "fracture_strain_pct" in ANCHOR_MODELS
        assert "fracture_strain_pct" not in FITTED_ANCHORS
        assert "fracture_MPa" not in FITTED_ANCHORS


class TestAnchorsForRow:
    @staticmethod
    def _row():
        return pd.Series({"E_GPa": 200.0, "uts_MPa": 600.0})

    @staticmethod
    def _predicted(**overrides):
        base = {
            "yield_MPa": np.array([400.0]),
            "uts_MPa": np.array([620.0]),
            "uniform_strain_pct": np.array([8.0]),
        }
        base.update(overrides)
        return base

    def test_derives_both_dependent_anchors_from_the_predicted_ones(self):
        anchors = _anchors_for_row(self._row(), self._predicted(), 0)
        assert anchors.uts_MPa == pytest.approx(620.0)
        assert anchors.fracture_MPa == pytest.approx(620.0 * POST_UTS_DROP_RATIO)
        assert anchors.fracture_strain_pct == pytest.approx(
            8.0 / UNIFORM_TO_FRACTURE_STRAIN_RATIO
        )

    def test_orderings_hold_for_the_derived_anchors(self):
        anchors = _anchors_for_row(self._row(), self._predicted(), 0)
        assert anchors.fracture_MPa < anchors.uts_MPa
        assert anchors.uniform_strain_pct < anchors.fracture_strain_pct

    def test_a_non_finite_prediction_falls_back_without_breaking_the_coupling(self):
        """If UTS prediction fails, sigma_f must still track whatever UTS is used."""
        anchors = _anchors_for_row(
            self._row(), self._predicted(uts_MPa=np.array([np.nan])), 0
        )
        assert anchors.uts_MPa == pytest.approx(600.0)
        assert anchors.fracture_MPa == pytest.approx(600.0 * POST_UTS_DROP_RATIO)
