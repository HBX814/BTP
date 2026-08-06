"""The report's prose must not drift from the tables printed above it.

Three sentences in `reports/final_report.md` previously stated numbers that
contradicted the tables right above them -- each found by an implementer
checking a figure against its source. These tests recompute the same figures
independently (from the modeling table, the curve descriptors, and the scalar
model comparison the report itself writes to disk) and assert the *rendered*
markdown agrees, so a future edit that reintroduces a stale or mismatched
number fails loudly instead of drifting silently.
"""

import re

import pandas as pd
import pytest

from src.evaluate.final_report import REPORT_PATH, generate_report
from src.features.targets import build_modeling_table
from src.models.scalar import best_model_per_target, paper_group


@pytest.fixture(scope="module")
def report_text():
    """Generate the report exactly once and share the text across every test
    below -- the slow part is the curve bake-off inside generate_report(),
    not any individual assertion."""
    generate_report()
    with open(REPORT_PATH, encoding="utf-8") as handle:
        return handle.read()


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table()


@pytest.fixture(scope="module")
def descriptors():
    return pd.read_csv("data/curve_descriptors.csv")


@pytest.fixture(scope="module")
def comparison(report_text):
    """The exact scalar comparison generate_report() just wrote. Reading it
    back and re-deriving `best`/`floor` here -- rather than hardcoding the
    report's own numbers -- is the independent recomputation these tests
    exist to perform; re-running the grouped CV a second time would only
    duplicate several minutes of work for the same answer."""
    return pd.read_csv("reports/scalar_model_comparison.csv")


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
        repaired = frame[
            frame["repair_condition"].notna() & (frame["repair_condition"] != "none")
        ]
        conditions = set(repaired["repair_condition"].unique())
        assert conditions == {"R1", "R2"}

        limitations = report_text.split("## 5. Limitations", 1)[1]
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
