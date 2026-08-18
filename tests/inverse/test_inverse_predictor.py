"""The seam the dashboard and the notebook both call.

The behaviour that matters most here is the one that has nothing to do with
optimisation: refusing to present a confident recipe for a target the model cannot
reach. A tool that answers "900 MPa from Al6061? Use 210 A" is worse than no tool.
"""

import pytest

from src.inverse.predictor import REACHABLE_PROPERTY_ERROR, InverseDesigner
from src.inverse.search import DesignTargets, FixedContext

FAST = dict(population_size=20, generations=8)


@pytest.fixture(scope="module")
def designer():
    return InverseDesigner()


class TestConstruction:
    def test_it_reuses_the_forward_predictor(self, designer):
        assert designer.forward is not None
        assert set(designer.forward.pipelines) >= {"yield_MPa", "uts_MPa"}

    def test_alloy_families_come_from_the_shared_dataset(self, designer):
        families = designer.alloy_families()
        assert "SS304" in families
        assert families == sorted(families)

    def test_input_options_cover_what_the_dashboard_needs(self, designer):
        options = designer.input_options()
        assert set(options) >= {
            "alloy_family",
            "tig_variant",
            "post_weld_condition",
            "repair_condition",
        }
        assert options["repair_condition"] == ["R0", "R1", "R2"]

    def test_a_forward_predictor_can_be_injected_and_is_not_rebuilt(self, designer):
        shared = InverseDesigner(forward=designer.forward)
        assert shared.forward is designer.forward

    def test_the_table_is_shared_with_the_forward_predictor_not_rebuilt(self, designer):
        assert designer.frame is designer.forward.frame


class TestDesign:
    # classmethod, not an instance method: pytest deprecates instance-method fixtures
    # at class scope, and this suite keeps its output pristine.
    @pytest.fixture(scope="class")
    @classmethod
    def reachable(cls, designer):
        return designer.design(
            DesignTargets(uts_MPa=560.0, yield_MPa=330.0),
            FixedContext(alloy_family="SS304"),
            **FAST,
        )

    def test_a_reachable_target_is_marked_reachable(self, reachable):
        assert reachable.reachable is True
        assert reachable.recipes[0].property_error <= REACHABLE_PROPERTY_ERROR

    def test_the_verdict_is_prose_a_user_can_read(self, reachable):
        assert isinstance(reachable.verdict, str)
        assert len(reachable.verdict) > 20

    def test_the_verdict_names_what_the_recipe_actually_delivers(self, reachable):
        assert f"{reachable.recipes[0].achieved['uts_MPa']:.0f}" in reachable.verdict

    def test_the_recipe_frame_names_every_box_from_the_architecture(self, reachable):
        columns = set(reachable.as_frame().columns)
        assert {
            "Current (A)",
            "Voltage (V)",
            "Travel speed (mm/min)",
            "Heat input (kJ/mm)",
            "Root size (mm)",
            "Filler",
        } <= columns

    def test_identifiability_travels_with_the_designer(self, designer):
        table = designer.identifiability()
        assert set(table["parameter"]) >= {
            "current_A",
            "haz_width_mm",
            "repair_condition",
        }

    def test_identifiability_is_measured_once_and_cached(self, designer):
        assert designer.identifiability() is designer.identifiability()

    def test_a_family_with_no_data_is_warned_about(self, designer):
        result = designer.design(
            DesignTargets(uts_MPa=500.0),
            FixedContext(alloy_family="not_a_real_alloy"),
            **FAST,
        )
        assert any("no" in warning.lower() for warning in result.warnings)


class TestUnreachableTargets:
    @pytest.fixture(scope="class")
    @classmethod
    def unreachable(cls, designer):
        """Al6061 predicts around 200 MPa; 900 is not available at any settings."""
        return designer.design(
            DesignTargets(uts_MPa=900.0),
            FixedContext(alloy_family="Al6061"),
            **FAST,
        )

    def test_it_is_marked_unreachable(self, unreachable):
        assert unreachable.reachable is False

    def test_the_verdict_says_so_and_reports_what_is_achievable(self, unreachable):
        lowered = unreachable.verdict.lower()
        assert "not reachable" in lowered or "outside" in lowered
        assert f"{unreachable.recipes[0].achieved['uts_MPa']:.0f}" in unreachable.verdict

    def test_recipes_are_still_returned_as_the_closest_available(self, unreachable):
        assert unreachable.recipes

    def test_a_request_with_no_targets_is_refused(self, designer):
        with pytest.raises(ValueError):
            designer.design(DesignTargets(), FixedContext(alloy_family="SS304"), **FAST)

    def test_targets_of_zero_count_as_no_targets(self, designer):
        """The dashboard's sliders reach 0, which is how a user says 'ignore this'."""
        with pytest.raises(ValueError):
            designer.design(
                DesignTargets(yield_MPa=0.0, uts_MPa=0.0, elongation_pct=0.0),
                FixedContext(alloy_family="SS304"),
                **FAST,
            )
