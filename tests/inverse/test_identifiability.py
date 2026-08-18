"""Roles are declared; the evidence for them is measured. These tests make the two
police each other.

The point is not to freeze today's numbers. It is that if the data later supports
searching a parameter currently pinned as user-set -- say a paper arrives that varies
bevel angle within itself -- the declared role becomes false and a test says so,
instead of the module quietly continuing to call it unrecoverable.
"""

import pytest

from src.features.targets import build_modeling_table
from src.inverse.identifiability import (
    PARAMETER_ROLES,
    SIGNAL_THRESHOLD_MPa,
    between_paper_variance_share,
    forward_sensitivity,
    identifiability_table,
)
from src.inverse.space import SEARCHED_PARAMETERS
from src.models.predictor import CurvePredictor


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor()


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


@pytest.fixture(scope="module")
def sensitivity(predictor):
    return forward_sensitivity(predictor)


@pytest.fixture(scope="module")
def table(predictor, frame):
    return identifiability_table(predictor, frame)


class TestForwardSensitivity:
    def test_every_swept_parameter_gets_a_row(self, sensitivity):
        assert not sensitivity.empty
        assert {"parameter", "uts_swing_MPa", "yield_swing_MPa"} <= set(
            sensitivity.columns
        )

    def test_swings_are_non_negative(self, sensitivity):
        assert (sensitivity["uts_swing_MPa"] >= 0).all()
        assert (sensitivity["yield_swing_MPa"] >= 0).all()

    def test_repair_condition_moves_the_forward_model_not_at_all(self, sensitivity):
        """The measurement the whole 'user-set' decision rests on."""
        indexed = sensitivity.set_index("parameter")
        assert indexed.loc["repair_condition", "uts_swing_MPa"] < SIGNAL_THRESHOLD_MPa
        assert indexed.loc["repair_condition", "yield_swing_MPa"] < SIGNAL_THRESHOLD_MPa

    def test_current_does_move_the_forward_model(self, sensitivity):
        """The converse measurement, so the sweep is not simply returning zeros."""
        indexed = sensitivity.set_index("parameter")
        assert indexed.loc["current_A", "uts_swing_MPa"] >= SIGNAL_THRESHOLD_MPa


class TestVarianceShare:
    def test_share_is_a_fraction(self, frame):
        shares = between_paper_variance_share(frame, ["current_A", "bevel_angle_deg"])
        assert (
            (shares["between_paper_share"] >= 0) & (shares["between_paper_share"] <= 1)
        ).all()

    def test_bevel_angle_never_varies_within_a_paper(self, frame):
        shares = between_paper_variance_share(frame, ["bevel_angle_deg"]).set_index(
            "parameter"
        )
        assert shares.loc["bevel_angle_deg", "papers_that_vary_it"] == 0

    def test_a_column_with_no_data_is_reported_not_crashed(self, frame):
        empty = frame.assign(haz_width_mm=float("nan"))
        shares = between_paper_variance_share(empty, ["haz_width_mm"]).set_index(
            "parameter"
        )
        assert shares.loc["haz_width_mm", "n_rows"] == 0


class TestRolesAgreeWithTheEvidence:
    def test_every_declared_role_appears_in_the_table(self, table):
        assert set(table["parameter"]) == set(PARAMETER_ROLES)

    def test_every_searched_parameter_is_declared_searched(self, table):
        searched = set(table.loc[table["role"] == "searched", "parameter"])
        assert set(SEARCHED_PARAMETERS) <= searched

    def test_searched_parameters_clear_the_signal_threshold(self, table):
        """If one stops moving the model, it should stop being searched."""
        for _, row in table[table["role"] == "searched"].iterrows():
            assert (
                max(row["uts_swing_MPa"], row["yield_swing_MPa"]) >= SIGNAL_THRESHOLD_MPa
            ), f"{row['parameter']} is searched but moves the model by nothing"

    def test_parameters_pinned_as_user_set_carry_no_signal(self, table):
        """The converse: nothing is excluded that the evidence says is recoverable."""
        for _, row in table[table["role"] == "user_set"].iterrows():
            assert (
                max(row["uts_swing_MPa"], row["yield_swing_MPa"]) < SIGNAL_THRESHOLD_MPa
            ), f"{row['parameter']} is pinned as user-set but does move the model"

    def test_haz_width_is_not_determinable_and_says_why(self, table):
        row = table.set_index("parameter").loc["haz_width_mm"]
        assert row["role"] == "not_determinable"
        assert row["n_rows"] < 30

    def test_nothing_is_searched_that_is_not_in_the_search_space(self, table):
        """`role` is what the module *does*, and it must match what it actually does.

        Otherwise the table is a second, decorative declaration that can drift from
        SEARCHED_PARAMETERS without anything noticing.
        """
        searched = set(table.loc[table["role"] == "searched", "parameter"])
        assert searched == set(SEARCHED_PARAMETERS)

    def test_haz_width_is_excluded_for_its_data_not_for_a_flat_response(self, table):
        """A deliberately awkward test, because the honest story here is awkward.

        HAZ width is excluded, but not for the reason bevel angle and repair condition
        are: the forward model does respond to it. It is excluded because 16 rows from
        7 papers back that response and because a HAZ width is measured after welding
        rather than chosen before it. If someone later reads the swing column and
        'promotes' it to a searched output, this test is what stops them.
        """
        row = table.set_index("parameter").loc["haz_width_mm"]
        assert row["n_rows"] < 30, "the exclusion rests on how few rows report it"
        assert "measured after welding" in row["basis"]
        assert "not a setting" in row["basis"]

    def test_the_table_carries_a_basis_for_every_row(self, table):
        assert table["basis"].str.len().gt(0).all()
