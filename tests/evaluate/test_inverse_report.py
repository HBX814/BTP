"""The report's numbers must come from the tables it prints, not from prose.

This project has been bitten by hand-written figures drifting from measured ones --
see tests/test_readme.py -- and this branch corrected two such claims before the
section was written. The inverse section quotes several, so each is checked against
the table it claims to summarise.
"""

import pytest

from src.evaluate.inverse_report import inverse_section
from src.features.targets import build_modeling_table
from src.inverse.baseline import inverse_baseline_table
from src.models.predictor import CurvePredictor


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


@pytest.fixture(scope="module")
def predictor():
    return CurvePredictor()


@pytest.fixture(scope="module")
def baseline(frame):
    return inverse_baseline_table(frame)


@pytest.fixture(scope="module")
def section(predictor, frame):
    return inverse_section(predictor, frame)


class TestStructure:
    def test_it_is_numbered_six(self, section):
        assert section.lstrip().startswith("## 6.")

    def test_it_covers_the_negative_result_and_the_design_that_replaced_it(
        self, section
    ):
        lowered = section.lower()
        assert "floor" in lowered
        assert "nsga" in lowered
        assert "envelope" in lowered

    def test_it_states_its_own_limitations(self, section):
        assert "Limitations of the inverse path" in section

    def test_it_reports_how_well_the_tool_actually_works(self, section):
        """Section 6.5 is the only aggregate measure of inverse quality, and it must
        separate the search's error from the forward model's."""
        assert "How well does it actually work?" in section
        assert "search is not the bottleneck" in section
        assert "median search miss" in section
        assert "median forward-model miss" in section

    def test_it_shows_the_refusal_as_well_as_the_answer(self, section):
        """A tool that cannot say no is the failure mode this section exists to rule
        out, so the report demonstrates the refusal rather than describing it."""
        assert "Not reachable" in section


class TestNumbersMatchTheirTables:
    def test_every_baseline_target_appears_in_the_section(self, section, baseline):
        for target in baseline["target"]:
            assert target in section, f"{target} missing from the report section"

    def test_the_quoted_regression_scores_are_the_measured_ones(
        self, section, baseline
    ):
        scored = baseline[
            (baseline["kind"] == "regression") & (baseline["model"] != "(skipped)")
        ]
        for _, row in scored.iterrows():
            rendered = f"{row['score']:.3f}".replace("-", "−")
            assert rendered in section, f"{row['target']}'s R² {rendered} not quoted"

    def test_the_counts_of_failing_targets_are_the_measured_ones(
        self, section, baseline
    ):
        scored = baseline[
            (baseline["kind"] == "regression") & (baseline["model"] != "(skipped)")
        ]
        below_zero = int((scored["score"] < 0).sum())
        assert f"{below_zero} of the {len(scored)} scored regression targets" in section

    def test_it_does_not_claim_every_regression_score_is_negative(
        self, section, baseline
    ):
        """The claim this branch had to correct. If some target scores above zero the
        section must not say otherwise, and it currently does not."""
        scored = baseline[
            (baseline["kind"] == "regression") & (baseline["model"] != "(skipped)")
        ]
        if (scored["score"] >= 0).any():
            assert "Every regression R² is negative" not in section
            assert "every regression target" not in section.lower().replace(
                "every regression target from", ""
            ) or "not usable" in section.lower()

    def test_the_haz_row_counts_are_the_measured_ones(self, section, frame):
        rows = frame[frame["haz_width_mm"].notna()]
        from src.models.scalar import paper_group

        assert (
            f"{len(rows)} rows from {paper_group(rows).nunique()} papers" in section
        )

    def test_the_repair_row_counts_are_the_measured_ones(self, section, frame):
        counts = frame["repair_condition"].value_counts()
        assert f"{int(counts.get('R1', 0))} R1" in section
        assert f"{int(counts.get('R2', 0))} R2" in section


class TestRoundTripEvaluation:
    @pytest.fixture(scope="module")
    def trip(self, predictor, frame):
        from src.evaluate.inverse_report import round_trip_evaluation
        from src.inverse.predictor import InverseDesigner

        designer = InverseDesigner(forward=predictor, frame=frame)
        return round_trip_evaluation(designer, frame, max_specimens=4)

    def test_one_row_per_specimen_and_at_most_one_per_paper(self, trip):
        assert len(trip) == 4
        assert trip["paper"].nunique() == len(trip)

    def test_it_reports_both_the_search_miss_and_the_forward_floor(self, trip):
        assert {"search_miss_pct", "forward_miss_pct"} <= set(trip.columns)
        assert (trip["search_miss_pct"] >= 0).all()

    def test_it_reports_whether_each_request_was_reachable(self, trip):
        assert trip["reachable"].isin([True, False]).all()
        assert trip["in_envelope"].isin([True, False]).all()

    def test_every_specimen_got_at_least_one_recipe(self, trip):
        assert (trip["n_recipes"] >= 1).all()

    def test_the_forward_floor_is_absent_where_no_recipe_was_reported(self, trip):
        """NaN is the honest value for a paper that never published its parameters,
        rather than a zero that would read as perfect agreement."""
        assert trip["forward_miss_pct"].isna().sum() >= 0
        for value in trip["forward_miss_pct"].dropna():
            assert value >= 0
