"""No notebook cell may assert something its own neighbours contradict.

Three defects of exactly one shape have now been found in these notebooks: a
markdown cell stating a number or an outcome that the code cell beside it does
not produce. A stale figure is recoverable; a claim contradicted by the output
printed under it is what makes a reader stop trusting the whole document.

Nothing here re-executes a notebook -- that costs minutes and belongs in
`python -m notebooks.build`. These tests instead pin the two halves of each
past defect: that the prose says what it should, and that the underlying fact
it now describes is still true of the data. If the data moves, the second half
fails and the prose has to be rewritten, which is the point.
"""

import pandas as pd
import pytest

from notebooks.content import NOTEBOOKS, load_cells
from src.models.scalar import MIN_GROUPS_FOR_CV


def _cells(stem: str) -> list[tuple[str, str]]:
    return load_cells(NOTEBOOKS[stem])


def _cell_containing(stem: str, kind: str, needle: str) -> str:
    """The one cell of ``kind`` in ``stem`` whose source contains ``needle``."""
    matches = [
        source for cell_kind, source in _cells(stem)
        if cell_kind == kind and needle in source
    ]
    assert len(matches) == 1, (
        f"{stem}: expected exactly one {kind} cell containing {needle!r}, "
        f"found {len(matches)}"
    )
    return matches[0]


def _sources(stem: str, kind: str) -> str:
    return "\n".join(source for cell_kind, source in _cells(stem) if cell_kind == kind)


class TestNotebook03DescribesHowKAndNAreProduced:
    """The negative-results cell used to say K and n were "recovered exactly, in
    closed form, by fitting the hardening law to each digitized curve" -- which
    conflates two different steps and contradicts itself besides. `fit_hollomon`
    is a log-log least-squares fit over a cleaned curve's rising branch, used
    only to build the *training targets*; at inference there is no curve at all
    and `hollomon_from_anchors` solves K and n from the *predicted* anchors.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def negative_results(cls):
        return _cell_containing("03_model_diagnostics", "md", "Two negative results")

    def test_names_the_closed_form_solver_and_the_predicted_anchors(
        self, negative_results
    ):
        assert "hollomon_from_anchors" in negative_results
        assert "predicted* anchors" in negative_results

    def test_names_the_training_target_fit_as_a_separate_earlier_step(
        self, negative_results
    ):
        assert "fit_hollomon" in negative_results
        assert "least-squares" in negative_results

    def test_does_not_claim_the_parameters_are_recovered_exactly_by_fitting(
        self, negative_results
    ):
        lowered = negative_results.lower()
        assert "recovered exactly" not in lowered
        assert "solved exactly from the curve" not in lowered

    def test_says_a_new_weld_has_no_curve_to_solve_from(self, negative_results):
        """The reason the closed-form route is needed, not a reason regression
        was unnecessary -- the inversion the old wording made."""
        assert "no digitized curve" in negative_results

    def test_fit_hollomon_really_is_a_least_squares_fit(self):
        """The prose's claim about the implementation, checked against it."""
        import inspect

        from src.curves.descriptors import fit_hollomon

        source = inspect.getsource(fit_hollomon)
        assert "polyfit" in source
        assert "np.log" in source

    def test_hollomon_from_anchors_clamps_n_as_the_prose_says(self):
        """`n` clamped to [0.01, 0.6] is stated in the cell; pin the bounds."""
        import inspect

        from src.models.curve import hollomon_from_anchors

        source = inspect.getsource(hollomon_from_anchors)
        assert "np.clip(n, 0.01, 0.6)" in source


class TestNotebook04DoesNotClaimTheEdgeCaseWarns:
    """`_USE_AND_MISUSE` claimed the P92/SS304L case at 650 C "warns"; its own
    `_CASES` cell printed zero warnings for it. The reason is not a heuristic
    that failed to fire -- there is no coverage heuristic at all. `predict()`
    emits a warning for exactly two things: a missing materials-reference row
    (or an inapplicable temperature knockdown), and NSGA-II repairing mutually
    inconsistent Stage-1 anchors.
    """

    EDGE_CASE_ALLOY = "P92_SS304L_dissimilar"
    EDGE_CASE_TEMP_C = 650.0

    @pytest.fixture(scope="class")
    @classmethod
    def prose(cls):
        return _sources("04_prediction_demo", "md")

    def test_does_not_claim_the_fourth_case_warns(self, prose):
        assert "sits and warns" not in prose
        assert "Any warnings this case prints are the point" not in prose

    def test_states_that_the_edge_case_printed_no_warning(self, prose):
        assert "printed no warning" in prose
        assert "**zero** warnings" in prose

    def test_says_the_warning_list_is_not_a_coverage_check(self, prose):
        assert "not a coverage check" in prose

    def test_names_the_in_envelope_case_as_the_one_that_warned(self, prose):
        assert "duplex 2205" in prose

    def test_the_edge_case_alloy_has_a_reference_row_so_nothing_warns(self):
        """First of the two real warning sources, checked directly: a missing
        row is what would have produced a warning here, and there isn't one."""
        from src.features.materials_reference import load_materials_reference

        reference = load_materials_reference("data/materials_reference.csv")
        assert self.EDGE_CASE_ALLOY in reference
        assert reference[self.EDGE_CASE_ALLOY]["E_GPa"] is not None

    def test_the_edge_case_temperature_is_inside_the_knockdown_curve(self):
        """The other build_input_row warning source: an out-of-range knockdown
        raises and is caught into a warning. 650 C for a steel family does not.
        """
        from src.features.temperature import modulus_at_temperature

        knocked = modulus_at_temperature(
            192.0, self.EDGE_CASE_TEMP_C, self.EDGE_CASE_ALLOY
        )
        assert 0 < knocked < 192.0


class TestNotebook02QualityTableHeading:
    """The heading said "curves whose traced peak is more than 5 % from the
    reported UTS" and then displayed `nlargest(3)` -- two of whose three rows
    are under 5 %.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def quality_cell(cls):
        return _cell_containing("02_curve_conditioning", "code", "nlargest(3, \"err\")")

    def test_the_three_row_table_is_labelled_as_the_three_largest(self, quality_cell):
        assert "three largest disagreements" in quality_cell

    def test_the_threshold_count_is_computed_not_asserted(self, quality_cell):
        assert "PEAK_ERROR_THRESHOLD_PCT = 5.0" in quality_cell
        assert "int(over_threshold.sum())" in quality_cell

    def test_does_not_label_three_rows_as_all_exceeding_the_threshold(
        self, quality_cell
    ):
        assert 'print("curves whose traced peak is more than 5 % from' not in quality_cell

    def test_exactly_one_curve_actually_exceeds_the_threshold(self):
        """Why the old label was false. If this count ever changes, the cell's
        computed heading follows it automatically -- but the prose in
        `_THE_UNRESOLVED_CASE` naming `rhode2024_fig6a_cr` would need review.
        """
        log = pd.read_csv("data/curve_cleaning_log.csv")
        error_pct = (
            100 * (log["peak_stress_MPa"] - log["reported_uts_MPa"]).abs()
            / log["reported_uts_MPa"]
        )
        over = log.loc[error_pct > 5.0, "name"].tolist()
        assert over == ["rhode2024_fig6a_cr.csv"]


class TestNotebook01CitesTheRealGroupGate:
    """`_WHY_SOME_TARGETS` said the working floor "sits at roughly ten papers".
    The enforced gate is `MIN_GROUPS_FOR_CV = 6`, and the target the sentence
    exists to explain (`hardness_HV`) has 5 papers -- excluded by 6, not by 10.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def why_some_targets(cls):
        return _cell_containing("01_dataset_exploration", "md", "`hardness_HV`")

    def test_cites_the_importable_gate_by_name_and_value(self, why_some_targets):
        assert "MIN_GROUPS_FOR_CV" in why_some_targets
        assert f"MIN_GROUPS_FOR_CV = {MIN_GROUPS_FOR_CV}" in why_some_targets

    def test_the_value_is_interpolated_rather_than_typed(self):
        """The markdown source is an f-string over the imported constant, so a
        change to the gate cannot leave the prose behind."""
        from notebooks.content import dataset_exploration

        assert str(MIN_GROUPS_FOR_CV) in dataset_exploration._WHY_SOME_TARGETS

    def test_no_longer_claims_a_floor_of_roughly_ten_papers(self, why_some_targets):
        assert "roughly ten papers" not in why_some_targets
        assert "ten papers" not in why_some_targets

    def test_the_availability_cell_prints_both_sides_of_the_gate(self):
        cell = _cell_containing(
            "01_dataset_exploration", "code", "target_availability(frame)"
        )
        assert "from src.models.scalar import MIN_GROUPS_FOR_CV" in cell
        assert "below the gate" in cell

    def test_hardness_HV_is_the_only_target_the_gate_excludes(self):
        """The claim the prose makes, measured. Every other target has enough
        papers, so nothing near ten is doing any work here.
        """
        from src.features.targets import build_modeling_table, target_availability

        availability = target_availability(build_modeling_table(output_path=None))
        below = availability.loc[
            availability["n_papers"] < MIN_GROUPS_FOR_CV, "target"
        ].tolist()
        assert below == ["hardness_HV"]

        clears = availability[availability["n_papers"] >= MIN_GROUPS_FOR_CV]
        assert int(clears["n_papers"].min()) >= 13
