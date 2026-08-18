"""The report's prose must not drift from the tables printed above it.

Three sentences in `reports/final_report.md` previously stated numbers that
contradicted the tables right above them -- each found by an implementer
checking a figure against its source. These tests recompute the same figures
independently (from the modeling table, the curve descriptors, and the scalar
model comparison the report itself writes to disk) and assert the *rendered*
markdown agrees, so a future edit that reintroduces a stale or mismatched
number fails loudly instead of drifting silently.

Every assertion below except one runs against a report the fixture regenerates
into a temp directory. That leaves a gap the fixture cannot close on its own --
a *committed* report that had drifted from its generator would satisfy all of
them -- so `TestTheCommittedReportIsNotStale` compares the tracked artifact
against that fresh regeneration directly.
"""

import re

import pandas as pd
import pytest

from src.evaluate.final_report import REPORT_PATH, generate_report
from src.features.targets import build_modeling_table
from src.models.scalar import best_model_per_target, paper_group


@pytest.fixture(scope="module")
def report_dir(tmp_path_factory):
    """Regenerate the whole report into a temp directory, exactly once.

    Into ``tmp_path``, not the tracked ``reports/`` tree: the fixture used to
    rewrite `final_report.md`, `scalar_model_comparison.csv`, `curve_bakeoff.csv`
    and every report figure in place, so merely running the suite left tracked
    files dirty with last-significant-figure float noise and `git status` stopped
    meaning anything. The slow part is the curve bake-off inside
    generate_report(), so it runs once and every test below shares the result.
    """
    directory = tmp_path_factory.mktemp("final_report")
    generate_report(output_dir=str(directory))
    return directory


@pytest.fixture(scope="module")
def report_text(report_dir):
    return (report_dir / "final_report.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table()


@pytest.fixture(scope="module")
def descriptors():
    return pd.read_csv("data/curve_descriptors.csv")


@pytest.fixture(scope="module")
def comparison(report_dir):
    """The exact scalar comparison generate_report() just wrote. Reading it
    back and re-deriving `best`/`floor` here -- rather than hardcoding the
    report's own numbers -- is the independent recomputation these tests
    exist to perform; re-running the grouped CV a second time would only
    duplicate several minutes of work for the same answer."""
    return pd.read_csv(report_dir / "scalar_model_comparison.csv")


class TestTheCommittedReportIsNotStale:
    """Every other test in this file asserts against a report the fixture just
    regenerated, so a *committed* report that had drifted from what the
    generator now produces would pass all of them. This is the assertion that
    catches that: the tracked artifact must equal a fresh run.

    Compared line by line rather than as one string so a failure names the
    diverging line instead of dumping 200 lines of markdown. The report rounds
    every number it prints, so it is byte-stable across runs even though the
    raw CSVs it writes alongside are not (they carry last-significant-figure
    float noise from run to run).
    """

    def test_committed_report_matches_a_fresh_regeneration(self, report_text):
        with open(REPORT_PATH, encoding="utf-8") as handle:
            committed = handle.read()

        fresh_lines = report_text.splitlines()
        committed_lines = committed.splitlines()
        first_difference = next(
            (
                index
                for index, (a, b) in enumerate(zip(committed_lines, fresh_lines))
                if a != b
            ),
            None,
        )
        assert first_difference is None, (
            f"{REPORT_PATH} line {first_difference + 1} is stale:\n"
            f"  committed: {committed_lines[first_difference]!r}\n"
            f"  fresh:     {fresh_lines[first_difference]!r}\n"
            "Regenerate with `python -m src.evaluate.final_report`."
        )
        assert len(committed_lines) == len(fresh_lines), (
            f"{REPORT_PATH} has {len(committed_lines)} lines, a fresh run has "
            f"{len(fresh_lines)}. Regenerate with "
            "`python -m src.evaluate.final_report`."
        )

    def test_generating_elsewhere_does_not_touch_the_committed_tree(self, report_dir):
        """The fixture's whole point: the artifacts land under tmp_path."""
        for name in [
            "final_report.md", "scalar_model_comparison.csv", "curve_bakeoff.csv",
            "shap_by_family.csv",
        ]:
            assert (report_dir / name).exists(), f"{name} not written to output_dir"
        assert (report_dir / "figures" / "predicted_vs_measured.png").exists()


class TestRepairAndMaragingCounts:
    """Step 1: the limitations section's repair-condition/maraging sentence
    used to say 3 and 1 papers, and named an `R0` condition absent from the
    data entirely."""

    def test_paper_counts_match_the_modeling_table(self, report_text, frame):
        repaired = frame[
            frame["repair_condition"].notna() & (frame["repair_condition"] != "none")
        ]
        maraging = frame[frame["alloy_family"] == "maraging_18Ni300"]
        repaired_papers = paper_group(repaired).nunique()
        maraging_papers = paper_group(maraging).nunique()

        # Measured directly, not assumed -- pins the brief's stated values so a
        # change in the underlying data is visible here rather than only in prose.
        assert repaired_papers == 2
        assert maraging_papers == 2

        assert f"{len(repaired)} rows from {repaired_papers} papers" in report_text
        assert f"{len(maraging)} rows from {maraging_papers} papers" in report_text

    def test_no_R0_repair_condition_exists_or_is_claimed(self, frame, report_text):
        """§5 must not claim an R0 row exists, because none does.

        The slice is bounded at §6 rather than running to the end of the file. It used
        to run to EOF, which was the same thing while §5 was last; §6 then appended the
        inverse-design section, where `R0` is correct and deliberate -- it is the
        schema's name for the unrepaired condition, presented to users in place of the
        dataset's `none`. Scoping the check to §5 keeps it testing what it was written
        to test rather than tripping over a section it predates.
        """
        repaired = frame[
            frame["repair_condition"].notna() & (frame["repair_condition"] != "none")
        ]
        conditions = set(repaired["repair_condition"].unique())
        assert conditions == {"R1", "R2"}

        limitations = report_text.split("## 5. Limitations", 1)[1].split("\n## 6.", 1)[0]
        assert "R0" not in limitations

    def test_sakai2015_is_named_as_the_paper_supplying_both_slices(
        self, frame, report_text
    ):
        """The prose claims one paper supplies both repair-condition and
        maraging rows; check that claim against the actual intersection."""
        repaired = frame[
            frame["repair_condition"].notna() & (frame["repair_condition"] != "none")
        ]
        maraging = frame[frame["alloy_family"] == "maraging_18Ni300"]
        shared = set(paper_group(repaired)) & set(paper_group(maraging))
        assert shared == {"sakai2015"}
        assert "`sakai2015`" in report_text


class TestElasticModulusPopulation:
    """Step 2: the elastic-modulus sentence used to quote a count and paper
    count from one filtered population alongside a max belonging to a larger,
    different one."""

    def test_count_paper_count_median_and_max_share_one_population(
        self, report_text, descriptors
    ):
        with_ratio = descriptors[descriptors["apparent_E_ratio"].notna()]
        ratio = with_ratio["apparent_E_ratio"]
        ratio_papers = with_ratio["paper_id"].str.replace(r"_.*", "", regex=True).nunique()

        assert len(with_ratio) == 43
        assert ratio_papers == 13

        limitations = report_text.split("## 5. Limitations", 1)[1]
        match = re.search(
            r"Across (\d+)\s+curves from (\d+) papers the apparent modulus is a "
            r"median of\s+([\d.]+)x the handbook value \(max ([\d.]+)\)",
            limitations,
        )
        assert match is not None, limitations[:400]
        rendered_count, rendered_papers, rendered_median, rendered_max = match.groups()

        assert int(rendered_count) == len(with_ratio)
        assert int(rendered_papers) == ratio_papers
        assert float(rendered_median) == round(float(ratio.median()), 2)
        assert float(rendered_max) == round(float(ratio.max()), 2)

    def test_max_is_not_the_smaller_filtered_populations_max(self, descriptors):
        """Pins the original defect: additionally requiring reported_yield_MPa
        shrinks both the count and the max. The report must not quote the
        larger population's count with the smaller population's max."""
        with_ratio = descriptors[descriptors["apparent_E_ratio"].notna()]
        stricter = with_ratio[with_ratio["reported_yield_MPa"].notna()]

        assert len(stricter) < len(with_ratio)
        assert stricter["apparent_E_ratio"].max() < with_ratio["apparent_E_ratio"].max()


class TestHollomonAndElongationFloorClaims:
    """Step 4: hollomon_K clears its own mean-predictor floor by a small
    margin; the report must not claim it falls below it. elongation_pct is
    checked for the same mistake."""

    def _best_and_floor(self, comparison, target):
        best = best_model_per_target(comparison)
        floor = comparison[comparison["model"] == "Mean predictor"]
        r2 = float(best.loc[best.target == target, "r2"].iloc[0])
        floor_r2 = float(floor.loc[floor.target == target, "r2"].iloc[0])
        return r2, floor_r2

    def test_hollomon_n_falls_below_its_floor_and_the_report_says_so(
        self, report_text, comparison
    ):
        n_r2, n_floor = self._best_and_floor(comparison, "hollomon_n")
        assert n_r2 < n_floor  # genuinely below -- unlike hollomon_K

        match = re.search(
            r"`hollomon_n`\s*\(best real model R² (-?[\d.]+) against a "
            r"(-?[\d.]+) floor\)\s+is not\s+predictable",
            report_text,
        )
        assert match is not None, report_text[report_text.find("hollomon_n"):][:300]
        rendered_r2, rendered_floor = match.groups()
        assert float(rendered_r2) == round(n_r2, 3)
        assert float(rendered_floor) == round(n_floor, 3)

    def test_hollomon_K_clears_its_floor_and_the_report_says_so(
        self, report_text, comparison
    ):
        k_r2, k_floor = self._best_and_floor(comparison, "hollomon_K")
        beats_floor = k_r2 > k_floor
        assert beats_floor  # measured: -0.052 > -0.057

        match = re.search(
            r"`hollomon_K`\s*\(R² (-?[\d.]+) against a\s+(-?[\d.]+) floor\)\s+"
            r"technically clears its own floor",
            report_text,
        )
        assert match is not None, report_text[report_text.find("hollomon_K"):][:300]
        rendered_r2, rendered_floor = match.groups()
        assert float(rendered_r2) == round(k_r2, 3)
        assert float(rendered_floor) == round(k_floor, 3)

        # The old, false claim must be gone.
        assert "both fall below the mean-predictor floor" not in report_text

    def test_elongation_pct_sentence_does_not_claim_it_falls_below_its_floor(
        self, report_text, comparison
    ):
        """elongation_pct also beats its own floor (-0.071 > -0.120). Its
        existing sentence never claimed otherwise; this pins that it stays
        that way rather than acquiring the hollomon_K mistake later."""
        r2, floor_r2 = self._best_and_floor(comparison, "elongation_pct")
        assert r2 > floor_r2

        section = report_text.split("### What did not work", 1)[1]
        elongation_line = next(
            line for line in section.splitlines() if "elongation_pct" in line
        )
        assert "floor" not in elongation_line.lower()
        assert "below" not in elongation_line.lower()
