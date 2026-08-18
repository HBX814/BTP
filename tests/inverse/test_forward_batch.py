"""The batch path must agree with the shipped per-row path, exactly.

This module exists only for speed. The moment it disagrees with
``CurvePredictor.predict_anchors`` it is a second, silently different forward model,
and every recipe the search returns is scored against the wrong thing. That is what
the parity test pins.
"""

import numpy as np
import pytest

from src.inverse.forward_batch import PROPERTY_COLUMNS, build_batch, predict_properties
from src.models.curve import UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.predictor import CurvePredictor

CONTEXT = dict(
    alloy_family="SS304",
    tig_variant="standard",
    post_weld_condition="as_welded",
    repair_condition="none",
    test_temp_C=25.0,
    gas_flow_L_min=12.0,
    thickness_mm=6.0,
    bevel_angle_deg=60.0,
)

# CONTEXT plus a process recipe, for the cases that sweep something other than the
# process parameters and so need them supplied rather than carried by the candidates.
FULL_CONTEXT = dict(
    CONTEXT,
    current_A=150.0,
    voltage_V=14.0,
    travel_speed_mm_min=150.0,
    root_gap_mm=1.5,
    n_passes=2,
)

CANDIDATES = [
    dict(current_A=120.0, voltage_V=12.0, travel_speed_mm_min=100.0,
         root_gap_mm=1.0, n_passes=2, filler="ER308L"),
    dict(current_A=200.0, voltage_V=16.0, travel_speed_mm_min=250.0,
         root_gap_mm=2.0, n_passes=3, filler="ER316L"),
    dict(current_A=90.0, voltage_V=10.0, travel_speed_mm_min=400.0,
         root_gap_mm=0.5, n_passes=1, filler="ER310"),
]


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor()


class TestBatchShape:
    def test_one_row_per_candidate(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        assert len(batch) == len(CANDIDATES)

    def test_the_searched_values_land_in_the_row(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        assert batch["current_A"].tolist() == [120.0, 200.0, 90.0]
        assert batch["filler"].tolist() == ["ER308L", "ER316L", "ER310"]

    def test_heat_input_is_derived_not_carried(self, predictor):
        """HI = eta x 0.06 x V I / v must hold by construction for every candidate.

        The constant is written out rather than taken from
        ``compute_heat_input_kj_mm``, which would make this test tautological. 0.036
        is that function's 0.6 arc efficiency folded in; if the shipped efficiency
        ever changes, this fails and says so.
        """
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        expected = (
            0.036 * batch["voltage_V"] * batch["current_A"] / batch["travel_speed_mm_min"]
        )
        assert np.allclose(batch["heat_input_kJ_mm"], expected)

    def test_context_is_broadcast_to_every_row(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        assert set(batch["alloy_family"]) == {"SS304"}
        assert set(batch["bevel_angle_deg"]) == {60.0}

    def test_an_empty_candidate_list_is_refused(self, predictor):
        with pytest.raises(ValueError):
            build_batch(predictor, CONTEXT, [])

    def test_a_field_outside_the_search_set_is_still_applied(self, predictor):
        """The bug this test exists for: build_batch used to write only the six
        fields the search varies, so identifiability's sweeps over bevel angle and
        HAZ width were silently no-ops reporting a 0.0 response for parameters that
        had never been varied."""
        base = {
            key: value for key, value in FULL_CONTEXT.items() if key != "bevel_angle_deg"
        }
        batch = build_batch(
            predictor, base, [{"bevel_angle_deg": 30.0}, {"bevel_angle_deg": 75.0}]
        )
        assert batch["bevel_angle_deg"].tolist() == [30.0, 75.0]

    def test_a_categorical_field_outside_the_search_set_is_applied(self, predictor):
        base = {
            key: value
            for key, value in FULL_CONTEXT.items()
            if key != "repair_condition"
        }
        batch = build_batch(
            predictor, base, [{"repair_condition": "none"}, {"repair_condition": "R2"}]
        )
        assert batch["repair_condition"].tolist() == ["none", "R2"]

    def test_a_field_the_model_row_does_not_have_is_refused(self, predictor):
        """Silently dropping it would look exactly like a parameter with no effect."""
        with pytest.raises(KeyError):
            build_batch(predictor, CONTEXT, [{"not_a_real_column": 1.0}])

    def test_a_candidate_omitting_a_field_keeps_the_template_value(self, predictor):
        batch = build_batch(
            predictor, FULL_CONTEXT, [{"current_A": 200.0}, {"voltage_V": 20.0}]
        )
        template = predictor.build_input_row(**FULL_CONTEXT)
        assert batch["current_A"].iloc[1] == template["current_A"].iloc[0]
        assert batch["voltage_V"].iloc[0] == template["voltage_V"].iloc[0]

    def test_a_context_without_a_process_recipe_leaves_heat_input_empty(self, predictor):
        """A caller sweeping bevel angle alone should not have to supply V, I and v.
        The forward path leaves heat input unset there and lets the model impute; this
        must do the same rather than raise."""
        batch = build_batch(predictor, CONTEXT, [{"bevel_angle_deg": 45.0}])
        assert batch["heat_input_kJ_mm"].isna().all()


class TestParityWithTheShippedPath:
    def test_batch_properties_match_predict_anchors_row_by_row(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        properties = predict_properties(predictor, batch)

        for index, candidate in enumerate(CANDIDATES):
            row = predictor.build_input_row(**CONTEXT, **candidate)
            anchors = predictor.predict_anchors(row)
            assert properties["yield_MPa"].iloc[index] == pytest.approx(
                anchors.yield_MPa, rel=1e-9
            )
            assert properties["uts_MPa"].iloc[index] == pytest.approx(
                anchors.uts_MPa, rel=1e-9
            )
            assert properties["uniform_strain_pct"].iloc[index] == pytest.approx(
                anchors.uniform_strain_pct, rel=1e-9
            )

    def test_elongation_is_the_fracture_strain_not_the_uniform_strain(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        properties = predict_properties(predictor, batch)
        assert np.allclose(
            properties["elongation_pct"],
            properties["uniform_strain_pct"] / UNIFORM_TO_FRACTURE_STRAIN_RATIO,
        )

    def test_every_property_column_is_present_and_finite(self, predictor):
        batch = build_batch(predictor, CONTEXT, CANDIDATES)
        properties = predict_properties(predictor, batch)
        assert list(properties.columns) == PROPERTY_COLUMNS
        assert np.isfinite(properties.to_numpy(dtype=float)).all()
