"""The dashboard is thin, so these tests cover the seam rather than the widgets:
that both tabs share one loaded model set, and that the inverse callback returns
what the four output components expect.
"""

import pandas as pd
import pytest

import app.dashboard as dashboard

# alloy, variant, pwht, repair, temp, thickness, bevel, gas,
# target yield, target uts, target elongation, population, generations
REQUEST = (
    "SS304", "standard", "as_welded", "R0", 25.0, 6.0, 60.0, 12.0,
    330.0, 560.0, 30.0, 20, 8,
)


class TestSharedModels:
    def test_the_designer_reuses_the_forward_predictor(self):
        """Two tabs, one load. Constructing a second CurvePredictor would reload
        every model and re-merge the dataset for the second tab."""
        assert dashboard.get_designer().forward is dashboard.get_predictor()

    def test_the_designer_is_built_once(self):
        assert dashboard.get_designer() is dashboard.get_designer()


class TestInverseCallback:
    # classmethod, not an instance method: pytest deprecates instance-method fixtures
    # at class scope, and this suite keeps its output pristine.
    @pytest.fixture(scope="class")
    @classmethod
    def outputs(cls):
        return dashboard.design_recipe(*REQUEST)

    def test_it_returns_the_four_components_the_ui_binds(self, outputs):
        assert len(outputs) == 4

    def test_the_recipe_table_is_a_frame_with_rows(self, outputs):
        recipes = outputs[1]
        assert isinstance(recipes, pd.DataFrame)
        assert not recipes.empty

    def test_the_recipe_table_names_the_architecture_boxes(self, outputs):
        columns = set(outputs[1].columns)
        assert {
            "Current (A)",
            "Voltage (V)",
            "Travel speed (mm/min)",
            "Heat input (kJ/mm)",
            "Root size (mm)",
            "Filler",
        } <= columns

    def test_the_identifiability_panel_shows_how_each_quantity_was_obtained(
        self, outputs
    ):
        table = outputs[2]
        assert isinstance(table, pd.DataFrame)
        assert {"Quantity", "How obtained", "Basis"} <= set(table.columns)
        obtained = set(table["How obtained"])
        assert "you set it" in obtained
        assert "not determinable" in obtained

    def test_the_verdict_is_markdown_text(self, outputs):
        assert isinstance(outputs[3], str)
        assert len(outputs[3]) > 20

    def test_a_curve_is_drawn_for_the_top_recipe(self, outputs):
        assert outputs[0] is not None

    def test_a_target_of_zero_on_every_property_is_reported_not_raised(self):
        """The sliders can reach 0; the callback must explain rather than traceback."""
        outputs = dashboard.design_recipe(
            "SS304", "standard", "as_welded", "R0", 25.0, 6.0, 60.0, 12.0,
            0.0, 0.0, 0.0, 20, 8,
        )
        assert outputs[1] is None
        assert "at least one" in outputs[3].lower()
        # The panel still renders, so the tab is not blank while the user reads why.
        assert isinstance(outputs[2], pd.DataFrame)


class TestBothTabsBuild:
    def test_the_app_builds_with_both_tabs(self):
        assert dashboard.build_app() is not None
