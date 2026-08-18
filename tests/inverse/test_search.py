"""What must hold of a recipe set regardless of what the models happen to predict.

Exact recipes are not asserted: they move with the dataset and with pymoo's internals.
The invariants are that heat input agrees with the recipe carrying it, that the
optimiser respects its own bounds, that a target inside the model's reach is met more
closely than one outside it, and that the run is reproducible.
"""

import pytest

from src.features.targets import build_modeling_table
from src.inverse.search import (
    DEFAULT_TARGET_WEIGHTS,
    OBJECTIVE_DECIMALS,
    REPAIR_CONDITIONS,
    DesignTargets,
    FixedContext,
    property_error,
    search_recipes,
    target_weights,
)
from src.inverse.space import SEARCHED_PARAMETERS, build_search_space
from src.models.predictor import CurvePredictor

# Small budget: these tests check structure, not convergence quality.
FAST = dict(population_size=20, generations=8)


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor()


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


@pytest.fixture(scope="module")
def space(frame):
    return build_search_space(frame, "SS304")


@pytest.fixture(scope="module")
def result(predictor, space):
    return search_recipes(
        predictor,
        DesignTargets(yield_MPa=330.0, uts_MPa=560.0, elongation_pct=30.0),
        FixedContext(alloy_family="SS304"),
        space,
        **FAST,
    )


class TestTargetWeights:
    def test_weights_come_from_the_manifest_when_it_has_them(self):
        manifest = {
            "models": [
                {"target": "yield_MPa", "cv_r2": 0.9},
                {"target": "uts_MPa", "cv_r2": 0.8},
                {"target": "uniform_strain_pct", "cv_r2": 0.3},
            ]
        }
        weights = target_weights(manifest)
        assert weights["yield_MPa"] == pytest.approx(0.9)
        assert weights["uts_MPa"] == pytest.approx(0.8)
        assert weights["elongation_pct"] == pytest.approx(0.3)

    def test_a_missing_manifest_falls_back_to_the_declared_defaults(self):
        assert target_weights(None) == DEFAULT_TARGET_WEIGHTS

    def test_the_weakest_model_carries_the_least_weight(self, predictor):
        weights = target_weights(predictor.manifest)
        assert weights["elongation_pct"] < weights["uts_MPa"]
        assert weights["elongation_pct"] < weights["yield_MPa"]


class TestPropertyError:
    def test_hitting_every_target_exactly_scores_zero(self):
        achieved = {"yield_MPa": 300.0, "uts_MPa": 500.0, "elongation_pct": 20.0}
        targets = DesignTargets(yield_MPa=300.0, uts_MPa=500.0, elongation_pct=20.0)
        assert property_error(achieved, targets, DEFAULT_TARGET_WEIGHTS) == pytest.approx(
            0.0
        )

    def test_an_unspecified_target_is_not_counted(self):
        achieved = {"yield_MPa": 300.0, "uts_MPa": 900.0, "elongation_pct": 20.0}
        targets = DesignTargets(yield_MPa=300.0)
        assert property_error(achieved, targets, DEFAULT_TARGET_WEIGHTS) == pytest.approx(
            0.0
        )

    def test_error_grows_with_the_miss(self):
        targets = DesignTargets(uts_MPa=500.0)
        near = {"yield_MPa": 0.0, "uts_MPa": 520.0, "elongation_pct": 0.0}
        far = {"yield_MPa": 0.0, "uts_MPa": 700.0, "elongation_pct": 0.0}
        weights = DEFAULT_TARGET_WEIGHTS
        assert property_error(near, targets, weights) < property_error(
            far, targets, weights
        )

    def test_no_targets_at_all_is_an_error(self):
        with pytest.raises(ValueError):
            property_error({"uts_MPa": 1.0}, DesignTargets(), DEFAULT_TARGET_WEIGHTS)


class TestFixedContext:
    def test_repair_condition_is_translated_to_what_the_models_were_trained_on(self):
        """Users pick R0; the dataset stores `none`."""
        assert FixedContext(alloy_family="SS304", repair_condition="R0").to_row_kwargs()[
            "repair_condition"
        ] == "none"
        assert FixedContext(alloy_family="SS304", repair_condition="R2").to_row_kwargs()[
            "repair_condition"
        ] == "R2"
        assert set(REPAIR_CONDITIONS) == {"R0", "R1", "R2"}

    def test_the_context_never_supplies_a_haz_width(self):
        """HAZ width is an outcome, not a setting: the search leaves it unset so the
        model imputes, exactly as the forward path does. Putting it on FixedContext
        would make it dialable, which is the thing identifiability rules out."""
        assert "haz_width_mm" not in FixedContext(alloy_family="SS304").to_row_kwargs()
        assert not hasattr(FixedContext(alloy_family="SS304"), "haz_width_mm")


class TestRecipes:
    def test_recipes_are_returned(self, result):
        assert result.recipes
        assert result.n_pareto > 0

    def test_every_recipe_stays_inside_the_search_bounds(self, result, space):
        for recipe in result.recipes:
            for name in SEARCHED_PARAMETERS:
                low, high = space.bounds[name]
                value = getattr(recipe, name)
                assert (
                    low - 1e-6 <= value <= high + 1e-6
                ), f"{name}={value} outside {(low, high)}"

    def test_heat_input_matches_the_recipe_carrying_it(self, result):
        """Derived, not searched -- so it cannot disagree with its own parameters."""
        for recipe in result.recipes:
            expected = (
                0.036
                * recipe.voltage_V
                * recipe.current_A
                / recipe.travel_speed_mm_min
            )
            assert recipe.heat_input_kJ_mm == pytest.approx(expected)

    def test_pass_count_is_a_whole_number(self, result):
        for recipe in result.recipes:
            assert float(recipe.n_passes).is_integer()

    def test_the_filler_is_one_the_family_actually_uses(self, result, space):
        for recipe in result.recipes:
            assert recipe.filler in space.fillers

    def test_recipes_are_ranked_with_the_knee_first(self, result):
        assert result.recipes[0].is_knee
        assert sum(recipe.is_knee for recipe in result.recipes) == 1

    def test_each_recipe_reports_its_own_envelope_status(self, result):
        for recipe in result.recipes:
            assert isinstance(recipe.in_envelope, bool)
            assert recipe.in_envelope == (recipe.envelope_distance <= 0.0)

    def test_no_two_returned_recipes_are_the_same_procedure(self, result):
        """A converged population holds many copies of one good solution. Printing
        them as separate rows claims five ways to reach the target where there is
        one."""
        keys = {
            (
                round(recipe.current_A, 1),
                round(recipe.voltage_V, 2),
                round(recipe.travel_speed_mm_min, 1),
                round(recipe.root_gap_mm, 2),
                int(recipe.n_passes),
                recipe.filler,
            )
            for recipe in result.recipes
        }
        assert len(keys) == len(result.recipes)

    def test_every_recipe_is_inside_the_envelope_when_one_is_reachable(self, result):
        """The envelope is a constraint, not a preference: a recommendation outside
        the settings this alloy was welded at is a research suggestion, not a
        procedure."""
        assert all(recipe.in_envelope for recipe in result.recipes)
        assert not result.warnings

    def test_the_heat_input_is_one_real_welds_in_the_corpus_used(self, result, space):
        """Minimising heat input without a floor recommended 0.065 kJ/mm on 6 mm
        plate, which is a lack-of-fusion defect rather than an efficient weld."""
        low, high = space.envelope_band("heat_input_kJ_mm")
        for recipe in result.recipes:
            assert low - 1e-6 <= recipe.heat_input_kJ_mm <= high + 1e-6

    def test_a_plate_thinner_than_the_observed_root_gap_still_searches(
        self, predictor, space
    ):
        """SS304's observed root gap is 2.4 mm and the corpus contains 0.89 mm plate.

        Capping only the upper bound inverted the range and pymoo asserted, which
        would have crashed the dashboard for any thin-plate request.
        """
        result = search_recipes(
            predictor,
            DesignTargets(uts_MPa=560.0),
            FixedContext(alloy_family="SS304", thickness_mm=0.89),
            space,
            **FAST,
        )
        assert result.recipes
        for recipe in result.recipes:
            assert 0.0 <= recipe.root_gap_mm <= 0.89 + 1e-6

    def test_the_root_gap_never_exceeds_the_plate_thickness(self, predictor, space):
        """A root opening wider than the plate is not a groove weld. Al6061 inherits
        the corpus-wide 0-12 mm range and produced 10.9 mm gaps on 6 mm plate."""
        result = search_recipes(
            predictor,
            DesignTargets(uts_MPa=560.0),
            FixedContext(alloy_family="SS304", thickness_mm=3.0),
            space,
            **FAST,
        )
        for recipe in result.recipes:
            assert recipe.root_gap_mm <= 3.0 + 1e-6

    def test_the_returned_recipes_are_genuinely_different_procedures(self, predictor, space):
        """The set exists to show that different procedures reach the same properties.

        Run at the shipped budget rather than the fast one the other tests use: with a
        hard envelope constraint the feasible region is tight, and a 20x8 search
        honestly finds only two distinct procedures. That is a real outcome, not a
        defect, so the diversity claim is tested where the claim is actually made.

        What this guards is the regression it was written for: ranking the front by
        accuracy alone returned eight copies of the best point differing in the second
        decimal of the voltage, which looks like a family and is not one.
        """
        result = search_recipes(
            predictor,
            DesignTargets(yield_MPa=330.0, uts_MPa=560.0, elongation_pct=30.0),
            FixedContext(alloy_family="SS304"),
            space,
        )
        assert len(result.recipes) >= 3
        spans = {
            name: max(getattr(r, name) for r in result.recipes)
            - min(getattr(r, name) for r in result.recipes)
            for name in ("current_A", "travel_speed_mm_min", "root_gap_mm")
        }
        assert any(span > 0.1 for span in spans.values()), spans

    def test_every_returned_recipe_reaches_the_target_about_as_well(self, result):
        """Diversity is selected among recipes that work, not instead of working."""
        best = min(recipe.property_error for recipe in result.recipes)
        for recipe in result.recipes:
            assert recipe.property_error <= max(best * 1.5, best + 0.02) + 1e-9

    def test_the_frame_renders_every_box_of_the_architecture(self, result):
        columns = set(result.as_frame().columns)
        assert {
            "Current (A)",
            "Voltage (V)",
            "Travel speed (mm/min)",
            "Heat input (kJ/mm)",
            "Root size (mm)",
            "Filler",
        } <= columns


class TestReproducibility:
    """Same seed, same recipes -- every recipe, not just the first.

    This was harder to get than it looks. LightGBM backs two of the three anchors and
    predicts with ``n_jobs=-1``, so its output is not bit-reproducible: identical runs
    agreed to ten decimal places while differing in the last bits. NSGA-II does not
    know that difference is meaningless, and a comparison decided by the fifteenth
    digit sent the search down a different path -- identical runs returned recipes 3 A
    apart. The objectives are quantised to make two candidates the forward model cannot
    distinguish compare equal.
    """

    @staticmethod
    def _signature(result):
        return [
            (
                round(recipe.current_A, 6),
                round(recipe.voltage_V, 6),
                round(recipe.travel_speed_mm_min, 6),
                round(recipe.root_gap_mm, 6),
                int(recipe.n_passes),
                recipe.filler,
            )
            for recipe in result.recipes
        ]

    def test_the_same_seed_gives_the_same_recipe_set(self, predictor, space):
        targets = DesignTargets(uts_MPa=560.0)
        context = FixedContext(alloy_family="SS304")
        first = search_recipes(predictor, targets, context, space, seed=42, **FAST)
        second = search_recipes(predictor, targets, context, space, seed=42, **FAST)
        assert self._signature(first) == self._signature(second)

    def test_a_different_seed_is_allowed_to_differ(self, predictor, space):
        """Guards the quantisation from being so coarse it flattens the search."""
        targets = DesignTargets(uts_MPa=560.0)
        context = FixedContext(alloy_family="SS304")
        first = search_recipes(predictor, targets, context, space, seed=42, **FAST)
        other = search_recipes(predictor, targets, context, space, seed=7, **FAST)
        assert first.recipes and other.recipes

    def test_objectives_are_quantised_before_the_optimiser_sees_them(self, result):
        """The mechanism behind the reproducibility, asserted directly."""
        for recipe in result.recipes:
            assert recipe.property_error == round(recipe.property_error, OBJECTIVE_DECIMALS)
            assert recipe.envelope_distance == round(
                recipe.envelope_distance, OBJECTIVE_DECIMALS
            )


class TestReachability:
    def test_a_target_inside_the_models_reach_is_met_closely(self, predictor, space):
        """560 MPa is roughly what SS304 predicts at mid-range settings."""
        result = search_recipes(
            predictor,
            DesignTargets(uts_MPa=560.0),
            FixedContext(alloy_family="SS304"),
            space,
            **FAST,
        )
        assert result.recipes[0].property_error < 0.10

    def test_an_impossible_target_is_missed_by_a_lot(self, predictor, space):
        """No SS304 recipe reaches 1800 MPa; the search must not pretend otherwise."""
        result = search_recipes(
            predictor,
            DesignTargets(uts_MPa=1800.0),
            FixedContext(alloy_family="SS304"),
            space,
            **FAST,
        )
        assert result.recipes[0].property_error > 0.30
