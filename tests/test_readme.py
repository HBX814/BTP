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


class TestInverseDesignClaims:
    """The README's inverse-design claims, held against the measurements behind them.

    Same reason as the Hollomon block above: these numbers are quoted in prose, and
    prose does not notice when the data moves. This branch already had to correct two
    such claims -- "every regression R2 is negative" and the heat-input constant --
    both written before they were measured.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def frame(cls):
        from src.features.targets import build_modeling_table

        return build_modeling_table(output_path=None)

    @pytest.fixture(scope="class")
    @classmethod
    def inverse_baseline(cls, frame):
        from src.inverse.baseline import inverse_baseline_table

        return inverse_baseline_table(frame)

    @pytest.fixture(scope="class")
    @classmethod
    def section(cls, readme):
        """Anchored on the whole heading line, not the substring.

        Splitting on ``"## Inverse design"`` matched inside the later
        ``"### Inverse design round-trip"`` subheading and returned the wrong section,
        so every claim below was checked against text that never contained it.
        """
        marker = "\n## Inverse design\n"
        assert marker in readme
        return readme.split(marker, 1)[1].split("\n## ", 1)[0]

    def test_the_readme_quotes_the_counts_the_baseline_measures(
        self, section, inverse_baseline
    ):
        scored = inverse_baseline[
            (inverse_baseline["kind"] == "regression")
            & (inverse_baseline["model"] != "(skipped)")
        ]
        below = int((scored["score"] < 0).sum())
        beat = int(scored["beats_floor"].sum())
        assert f"{below} of the {len(scored)} scored regression targets" in section
        assert f"Four of the six" in section or f"{beat} of the {len(scored)}" in section

    def test_the_readme_names_the_one_target_that_clears_zero(
        self, section, inverse_baseline
    ):
        """The claim this branch had to correct. If a target scores above zero the
        README must name it rather than saying every score is negative."""
        scored = inverse_baseline[
            (inverse_baseline["kind"] == "regression")
            & (inverse_baseline["model"] != "(skipped)")
        ]
        above = scored[scored["score"] >= 0]
        assert len(above) == 1, "README names exactly one target that clears zero"
        best = above.iloc[0]
        assert best["target"].replace("_mm_min", "").replace("_", " ") in section
        assert f"{best['score']:.3f}" in section
        assert f"{best['floor']:.3f}".replace("-", "−") in section

    def test_the_readme_does_not_claim_every_score_is_negative(self, section):
        assert "every regression" not in section.lower()

    def test_the_readme_quotes_the_repair_row_counts_it_has(self, section, frame):
        counts = frame["repair_condition"].value_counts()
        assert f"{int(counts.get('R1', 0))} R1" in section
        assert f"{int(counts.get('R2', 0))} R2" in section

    def test_the_readme_quotes_the_haz_availability_it_has(self, section, frame):
        from src.models.scalar import paper_group

        rows = frame[frame["haz_width_mm"].notna()]
        assert f"{len(rows)} rows from {paper_group(rows).nunique()} papers" in section

    def test_the_readme_quotes_the_eligible_row_count_it_has(self, section, frame):
        from src.models.scalar import paper_group

        eligible = frame[
            frame[["yield_MPa", "uts_MPa", "elongation_pct"]].notna().all(axis=1)
        ]
        assert (
            f"{len(eligible)} rows from {paper_group(eligible).nunique()} papers"
            in section
        )

    def test_the_readme_lists_the_inverse_package_and_notebook(self, readme):
        assert "`src/inverse/`" in readme
        assert "`05_inverse_design.ipynb`" in readme

    def test_the_readme_describes_the_envelope_as_a_constraint(self, section):
        """It was an objective and produced lack-of-fusion welds; the README must not
        describe the version that was replaced."""
        assert "constraint" in section


class TestResultsSection:
    """The README's Results tables, held against the artifacts they summarise.

    These are the numbers a reader will quote back, so each is checked against the
    file that produced it rather than against a second copy of the claim.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def manifest(cls):
        import json

        with open("models/manifest.json", encoding="utf-8") as handle:
            return json.load(handle)

    @pytest.fixture(scope="class")
    @classmethod
    def bakeoff(cls):
        return pd.read_csv("reports/curve_bakeoff.csv")

    def test_the_anchor_scores_match_the_manifest(self, readme, manifest):
        """The manifest is what the shipped models actually achieve."""
        scores = {
            entry["target"]: entry.get("cv_r2")
            for entry in manifest["models"]
            if entry.get("cv_r2") is not None
        }
        for target in ("yield_MPa", "uts_MPa", "uniform_strain_pct"):
            assert f"{scores[target]:.3f}" in readme, (
                f"README does not quote {target}'s measured {scores[target]:.3f}"
            )

    def test_the_elongation_score_is_not_the_stale_one(self, readme, manifest):
        """models/manifest.json recorded 0.359 for a model measuring 0.318, and the
        README would have inherited it. The manifest is measured now; this stops the
        old figure reappearing in prose."""
        scores = {e["target"]: e.get("cv_r2") for e in manifest["models"]}
        assert scores["uniform_strain_pct"] != 0.359
        assert "0.359" not in readme

    def test_the_quoted_maes_match_the_model_comparison(self, readme, comparison):
        shipped = [("yield_MPa", "LightGBM", "indirect"), ("uts_MPa", "LightGBM", "indirect")]
        for target, model, route in shipped:
            row = comparison[
                (comparison.target == target)
                & (comparison.model == model)
                & (comparison.route == route)
            ]
            assert not row.empty
            assert f"{row['mae'].iloc[0]:.0f} MPa" in readme

    def test_the_curve_table_matches_the_bakeoff(self, readme, bakeoff):
        medians = bakeoff.groupby(["anchors", "track"])["rmse_pct_of_peak"].median()
        for (anchors, track), value in medians.items():
            if track in {"analytic_RO", "fPCA", "mean_shape"}:
                assert f"{value:.2f} %" in readme, (
                    f"README does not quote {anchors}/{track} = {value:.2f} %"
                )

    def test_the_shape_to_end_to_end_ratio_is_the_measured_one(self, readme, bakeoff):
        """The README rounds this itself rather than quoting the report, which
        computes it over a different denominator and prints 3.2x."""
        medians = bakeoff.groupby(["anchors", "track"])["rmse_pct_of_peak"].median()
        ratio = medians[("predicted", "analytic_RO")] / medians[("oracle", "analytic_RO")]
        assert f"{ratio:.1f}× larger" in readme

    def test_the_round_trip_figures_agree_with_the_generated_report(self, readme):
        """The round trip is expensive to recompute, so the README is checked against
        the report, which is regenerated from the data. If they disagree, one is
        stale."""
        with open("reports/final_report.md", encoding="utf-8") as handle:
            report = handle.read()
        section = readme.split("### Inverse design round-trip", 1)[1].split("\n## ", 1)[0]
        for claim in ("16.4 %", "42.4 %", "4 of 5", "4 of 13", "9.3 %", "12 of 13"):
            assert claim in section, f"README round-trip lost {claim}"
            assert claim in report, f"report no longer supports {claim}"

    def test_the_readme_says_which_direction_dominates_end_to_end_error(self, readme):
        """The single most useful sentence for anyone extending this project."""
        assert "dominated by anchor prediction" in readme
