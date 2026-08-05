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
