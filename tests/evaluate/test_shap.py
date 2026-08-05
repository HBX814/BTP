"""SHAP must explain the model that ships, not a same-named alternative."""

import numpy as np
import pytest

from src.evaluate.shap_analysis import shap_values_for, shipped_fit_target


class TestShippedFitTarget:
    def test_an_indirect_target_resolves_to_its_ratio(self):
        assert shipped_fit_target("uts_MPa") == "joint_efficiency_uts"
        assert shipped_fit_target("yield_MPa") == "joint_efficiency_yield"

    def test_a_direct_target_resolves_to_itself(self):
        assert shipped_fit_target("uniform_strain_pct") == "uniform_strain_pct"

    def test_every_indirect_route_resolves_away_from_its_absolute_target(self):
        from src.models.scalar import INDIRECT_ROUTES

        for target in INDIRECT_ROUTES:
            assert shipped_fit_target(target) != target


@pytest.fixture(scope="module")
def frame():
    from src.features.targets import build_modeling_table

    return build_modeling_table(output_path=None)


class TestShapValuesFor:
    def test_returns_one_attribution_per_row_and_feature(self, frame):
        values, names, rows = shap_values_for(
            frame, "joint_efficiency_uts", "LightGBM"
        )
        assert values.shape == (len(rows), len(names))
        assert len(rows) > 20

    def test_feature_names_are_stripped_of_transformer_prefixes(self, frame):
        _, names, _ = shap_values_for(frame, "joint_efficiency_uts", "LightGBM")
        assert not any("__" in name for name in names)
        assert "E_GPa" in names

    def test_rows_carry_alloy_family_for_downstream_grouping(self, frame):
        _, _, rows = shap_values_for(frame, "joint_efficiency_uts", "LightGBM")
        assert "alloy_family" in rows.columns
        assert rows["alloy_family"].notna().all()

    def test_attributions_are_finite(self, frame):
        values, _, _ = shap_values_for(frame, "joint_efficiency_uts", "LightGBM")
        assert np.isfinite(values).all()


class TestShapFigureExplainsTheShippedModel:
    """Pins the defect this module exists to fix.

    Without this, reverting shap_figure to fit `target` instead of its resolved
    fitted target leaves the whole suite green -- the figure would silently go back
    to attributing a model absent from the pipeline.
    """

    def test_an_indirect_target_is_reported_as_its_ratio_target(self, frame, tmp_path):
        from src.evaluate.final_report import shap_figure

        note = shap_figure(frame, "uts_MPa", "LightGBM", str(tmp_path / "shap.png"))
        assert "joint_efficiency_uts" in note
        assert "uts_MPa`" not in note

    def test_the_figure_is_written(self, frame, tmp_path):
        from src.evaluate.final_report import shap_figure

        path = tmp_path / "shap.png"
        shap_figure(frame, "uts_MPa", "LightGBM", str(path))
        assert path.exists() and path.stat().st_size > 0

    def test_a_direct_target_is_reported_under_its_own_name(self, frame, tmp_path):
        from src.evaluate.final_report import shap_figure

        note = shap_figure(
            frame, "uniform_strain_pct", "RandomForest", str(tmp_path / "s.png")
        )
        assert "uniform_strain_pct" in note

    def test_a_real_failure_is_not_swallowed_into_a_skip_note(self, frame, tmp_path):
        """A silently skipped figure in a thesis is worse than a crash.

        KeyError specifically, from model_zoo() rejecting the name. A bare Exception
        would also pass if shap_figure raised for some unrelated reason, which is the
        opposite of what this pins.
        """
        from src.evaluate.final_report import shap_figure

        with pytest.raises(KeyError):
            shap_figure(
                frame, "joint_efficiency_uts", "NoSuchModel", str(tmp_path / "s.png")
            )


class TestAlloyClass:
    def test_maps_the_austenitic_grades_together(self):
        from src.evaluate.shap_analysis import alloy_class

        for family in ["SS304H", "SS304", "SS316", "Super304HCu"]:
            assert alloy_class(family) == "austenitic_stainless"

    def test_every_dissimilar_family_maps_to_one_class(self):
        from src.evaluate.shap_analysis import alloy_class

        for family in [
            "P92_SS304L_dissimilar",
            "Al5083_Al7075_dissimilar",
            "HEA_CoCrFeMnNi_SS304_dissimilar",
        ]:
            assert alloy_class(family) == "dissimilar"

    def test_unmapped_and_missing_families_fall_into_other(self):
        from src.evaluate.shap_analysis import alloy_class

        assert alloy_class("SomeNewAlloy") == "other"
        assert alloy_class(None) == "other"

    def test_the_map_covers_every_family_in_the_dataset(self, frame):
        """A new alloy must not silently vanish into 'other' unnoticed."""
        from src.evaluate.shap_analysis import ALLOY_CLASSES

        families = set(frame["alloy_family"].dropna().unique())
        unmapped = sorted(families - set(ALLOY_CLASSES))
        assert not unmapped, f"unmapped alloy families: {unmapped}"


class TestShapByAlloyClass:
    # classmethod, not an instance method: pytest deprecates instance-method
    # fixtures at class scope and the warning would leave test output non-pristine.
    @pytest.fixture(scope="class")
    @classmethod
    def breakdown(cls, frame):
        from src.evaluate.shap_analysis import shap_by_alloy_class

        return shap_by_alloy_class(frame, "joint_efficiency_uts", "LightGBM")

    def test_has_the_declared_columns(self, breakdown):
        assert list(breakdown.columns) == [
            "target", "alloy_class", "feature", "mean_abs_shap", "n_rows",
        ]

    def test_thin_classes_are_pooled_into_other_not_dropped(self, breakdown, frame):
        """Every row must be accounted for; pooling is not discarding."""
        per_class = breakdown.groupby("alloy_class")["n_rows"].first()
        assert per_class.sum() == int(frame["joint_efficiency_uts"].notna().sum())

    def test_no_class_panel_falls_below_the_row_threshold(self, breakdown):
        thin = breakdown[breakdown["alloy_class"] != "other"]
        assert (thin["n_rows"] >= 10).all()

    def test_the_expected_classes_clear_the_threshold(self, breakdown):
        classes = set(breakdown["alloy_class"])
        assert {"austenitic_stainless", "dissimilar", "aluminium",
                "duplex_stainless"} <= classes

    def test_importances_are_non_negative(self, breakdown):
        assert (breakdown["mean_abs_shap"] >= 0).all()

    def test_writes_a_figure(self, breakdown, tmp_path):
        from src.evaluate.shap_analysis import shap_by_class_figure

        path = tmp_path / "shap_by_family.png"
        shap_by_class_figure(breakdown, "joint_efficiency_uts", str(path))
        assert path.exists() and path.stat().st_size > 0
