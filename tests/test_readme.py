"""The README is the front door, and it drifted from the report behind it.

`reports/final_report.md` is generated and test-guarded, so a false claim in it
gets caught. The README is hand-written, and it carried the exact sentence the
report had already been corrected for -- that direct regression on both Hollomon
parameters scored below a mean predictor -- through six edits on the branch that
made the correction. These tests hold the README's factual claims against the
same measured tables the report quotes.
"""

import pandas as pd
import pytest

from notebooks.content import NOTEBOOKS, load_cells
from src.models.scalar import best_model_per_target

README_PATH = "README.md"
COMPARISON_PATH = "reports/scalar_model_comparison.csv"


@pytest.fixture(scope="module")
def readme():
    with open(README_PATH, encoding="utf-8") as handle:
        return handle.read()


@pytest.fixture(scope="module")
def comparison():
    return pd.read_csv(COMPARISON_PATH)


def _best_and_floor(comparison: pd.DataFrame, target: str) -> tuple[float, float]:
    best = best_model_per_target(comparison)
    floor = comparison[comparison["model"] == "Mean predictor"]
    return (
        float(best.loc[best.target == target, "r2"].iloc[0]),
        float(floor.loc[floor.target == target, "r2"].iloc[0]),
    )


class TestHollomonClaim:
    def test_hollomon_K_clears_its_floor_in_the_data(self, comparison):
        """The measurement the README used to contradict."""
        k_r2, k_floor = _best_and_floor(comparison, "hollomon_K")
        assert k_r2 > k_floor
        assert k_r2 < 0  # clears its floor and is still useless

    def test_hollomon_n_falls_below_its_floor_in_the_data(self, comparison):
        n_r2, n_floor = _best_and_floor(comparison, "hollomon_n")
        assert n_r2 < n_floor

    def test_the_readme_does_not_claim_both_scored_below_a_mean_predictor(
        self, readme
    ):
        assert "scored *below* a mean predictor" not in readme

    def test_the_readme_quotes_both_scores_against_their_own_floors(
        self, readme, comparison
    ):
        n_r2, n_floor = _best_and_floor(comparison, "hollomon_n")
        k_r2, k_floor = _best_and_floor(comparison, "hollomon_K")
        # The README writes R² with a Unicode minus, as the report does.
        for value in (n_r2, n_floor, k_r2, k_floor):
            rendered = f"{value:.3f}".replace("-", "−")
            assert rendered in readme, f"README does not quote {rendered}"

    def test_the_readme_says_n_falls_below_and_K_clears(self, readme):
        """Checked over the whole bullet, not a single line: the sentence is
        hand-wrapped, so `hollomon_K` and the verb about it sit on different
        lines."""
        section = readme.split("## What is learned and what is physics", 1)[1]
        bullet = next(
            block for block in section.split("\n- ") if "hollomon_K" in block
        )
        assert "falls below" in bullet
        assert "clears its floor" in bullet
        assert bullet.index("falls below") < bullet.index("clears its floor")


class TestNotebookTable:
    def test_notebook_04_is_not_described_as_carrying_citations(self, readme):
        row = next(
            line for line in readme.splitlines()
            if "`04_prediction_demo.ipynb`" in line
        )
        assert "citation" not in row.lower()

    def test_notebook_04_really_has_no_citations(self):
        """Why that clause had to go: nothing in notebook 04 cites anything."""
        source = "\n".join(src for _, src in load_cells(NOTEBOOKS["04_prediction_demo"]))
        assert "bibliography" not in source.lower()
        assert "IEEE" not in source
        assert "references.csv" not in source
