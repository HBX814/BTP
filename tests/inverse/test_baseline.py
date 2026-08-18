"""The baseline exists to fail, and the tests assert that it fails honestly.

Not that it fails *specifically* -- a future corpus could make some target learnable,
and pinning R2 < 0 forever would be a test asserting the project cannot improve. What
is pinned is the protocol: the same grouped CV, the same floor, on the same rows, with
the classification floor being a real most-frequent baseline rather than accuracy
quoted alone.

The one exception is ``test_no_regression_target_is_usefully_learnable_on_this_corpus``,
which does assert the finding. It is the claim the whole design rests on, it is quoted
in the README and the report, and if it ever stops being true that is a result worth
failing a test over rather than discovering by accident.
"""

import numpy as np
import pytest

from src.features.targets import build_modeling_table
from src.inverse.baseline import (
    INVERSE_CLASSIFICATION_TARGETS,
    INVERSE_REGRESSION_TARGETS,
    REQUIRED_INPUTS,
    USABLE_R2,
    cross_validate_inverse_target,
    inverse_baseline_table,
)
from src.models.scalar import MIN_GROUPS_FOR_CV


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


@pytest.fixture(scope="module")
def table(frame):
    return inverse_baseline_table(frame)


class TestProtocol:
    def test_a_target_is_scored_only_on_rows_carrying_every_required_input(self, frame):
        result = cross_validate_inverse_target(frame, "current_A")
        eligible = frame[
            frame["current_A"].notna() & frame[REQUIRED_INPUTS].notna().all(axis=1)
        ]
        assert result["n"] <= len(eligible)

    def test_a_target_below_the_group_floor_is_skipped_not_scored(self, frame):
        """haz_width_mm has 4 papers with the inputs present; a score there is noise."""
        result = cross_validate_inverse_target(frame, "haz_width_mm")
        if result["n_papers"] < MIN_GROUPS_FOR_CV:
            assert result["model"] == "(skipped)"
            assert np.isnan(result["score"])

    def test_every_scored_row_carries_its_own_floor(self, table):
        scored = table[table["model"] != "(skipped)"]
        assert not scored.empty
        assert scored["floor"].notna().all()

    def test_regression_and_classification_rows_are_labelled(self, table):
        assert set(table["kind"]) <= {"regression", "classification"}
        regression = set(table.loc[table["kind"] == "regression", "target"])
        assert regression == set(INVERSE_REGRESSION_TARGETS)


class TestTheNegativeResultIsReportable:
    def test_every_requested_target_appears(self, table):
        expected = set(INVERSE_REGRESSION_TARGETS) | set(INVERSE_CLASSIFICATION_TARGETS)
        assert set(table["target"]) == expected

    def test_the_table_states_whether_each_target_beat_its_floor(self, table):
        scored = table[table["model"] != "(skipped)"]
        assert scored["beats_floor"].isin([True, False]).all()
        for _, row in scored.iterrows():
            assert row["beats_floor"] == (row["score"] > row["floor"])

    def test_no_regression_target_is_usable(self, table):
        """The finding the whole design rests on, stated as what it actually is.

        Not "every score is negative" -- that was the first draft of this test and it
        failed, because the full model zoo includes a Decision Tree that reaches
        R2 0.055 on travel speed where RandomForest and Ridge both score below zero.
        The true claim is weaker and still decisive: nothing here is usable.
        """
        regression = table[
            (table["kind"] == "regression") & (table["model"] != "(skipped)")
        ]
        assert not regression.empty
        assert (regression["score"] < USABLE_R2).all(), regression[
            ["target", "model", "score", "floor"]
        ].to_string()

    def test_the_best_regression_target_explains_almost_none_of_the_variance(
        self, table
    ):
        regression = table[
            (table["kind"] == "regression") & (table["model"] != "(skipped)")
        ]
        best = regression["score"].max()
        assert best < 0.2, (
            f"best inverse regression R2 is now {best:.3f}; the report and README "
            "describe this as explaining almost no variance and would need revising"
        )

    def test_most_regression_targets_are_worse_than_predicting_the_mean(self, table):
        """Beating a floor is not the same as being useful, and both are reported.

        Several targets clear their own mean-predictor floor while sitting far below
        R2 = 0 -- better than a constant, still worse than useless in absolute terms.
        The report says exactly that rather than quoting whichever half flatters.
        """
        regression = table[
            (table["kind"] == "regression") & (table["model"] != "(skipped)")
        ]
        below_zero = int((regression["score"] < 0).sum())
        assert below_zero > len(regression) / 2, regression[
            ["target", "model", "score", "floor"]
        ].to_string()

    def test_filler_classification_does_not_beat_its_floor(self, table):
        """25 classes over 9 papers: the model names the majority filler and stops."""
        row = table.set_index("target").loc["filler"]
        if row["model"] != "(skipped)":
            assert not row["beats_floor"]

    def test_repair_condition_accuracy_is_the_majority_class_trap(self, table):
        """High accuracy from answering 'none' every time. If the floor were not
        reported beside it, this row would read as a success."""
        row = table.set_index("target").loc["repair_condition"]
        if row["model"] != "(skipped)":
            assert row["floor"] > 0.9
            assert row["score"] - row["floor"] < 0.1
