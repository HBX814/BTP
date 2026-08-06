"""Cells for 01_dataset_exploration.ipynb."""

from src.models.scalar import MIN_GROUPS_FOR_CV

_INTRO = """# 1. Dataset exploration

Where the data comes from, what it covers, and where it is thin.
"""

_WHAT_THE_CORPUS_IS = """\
Every row in this corpus is a weld specimen transcribed by hand from a published
TIG-welding paper: process parameters (current, voltage, travel speed, gas flow),
the base and filler alloys, the test conditions, and whatever mechanical properties
that paper reported. Where a paper's stress-strain figure was legible, its curve was
additionally digitized point by point and cleaned onto a shared normalized grid,
giving the 43 curves referenced throughout this project.

The source PDFs live under `research_paper/`, which is **not** committed to this
repository -- they are third-party copyrighted material, not project output. What
is committed is the *result* of transcription: `data/dataset.csv` for specimen rows
and `data/curve_descriptors.csv` for curve-derived measurements. This notebook,
like every stage after extraction, reads only those assembled tables under `data/`,
joined below by `build_modeling_table`.
"""

_SETUP = """\
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import pandas as pd

from src.features.targets import build_modeling_table, target_availability
from src.models.scalar import paper_group

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 40)

frame = build_modeling_table(output_path=None)
papers = paper_group(frame)
print(f"{len(frame)} specimen rows from {papers.nunique()} papers")
print(f"{frame['curve_file'].notna().sum()} rows carry a digitized curve")
"""

_WHY_PER_PAPER = """\
The table below groups by alloy family and counts papers, not just rows, because a
row is not an independent observation of that family: specimens inside one paper
share a lab, an operator, a base-metal heat, and often a single test rig. `SS304H`
alone accounts for 50 of the 227 rows -- 22 percent of the corpus -- and all 50 come
from a single paper. A row count would make that family look thoroughly covered; a
paper count shows it is one experiment's worth of replicates.

This is also why every model in this project is scored with leave-one-paper-out
cross-validation rather than a row-wise split: a row-wise fold could put 49 of that
paper's specimens in training and evaluate on the 50th, which measures interpolation
within one paper, not generalization across papers.
"""

_COVERAGE = """\
coverage = (
    frame.assign(paper=papers)
    .groupby("alloy_family")
    .agg(rows=("alloy_family", "size"),
         papers=("paper", "nunique"),
         with_uts=("uts_MPa", "count"),
         with_curve=("curve_file", "count"))
    .sort_values("rows", ascending=False)
)
coverage
"""

_WHAT_DOMINATES = """\
The three panels below are a coverage check, not a design result: read them for what
slice of process space the corpus actually spans, not for a distribution to model.
Most specimens were tested at 25 C and left as-welded, with no post-weld heat
treatment, and the `standard` (constant-current, non-pulsed) TIG variant outnumbers
every other variant combined.

Room-temperature, as-welded, non-pulsed TIG is therefore not one condition among
several here -- it is most of the dataset. Any conclusion drawn about pulsed
current, PWHT, cryogenic or elevated-temperature behaviour, or the less common TIG
variants rests on a visibly narrower slice than the headline numbers suggest, and
should be read with the bar it stands on rather than assumed to generalize as
confidently as the room-temperature majority.
"""

_TEMPERATURE = """\
figure, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].hist(frame["test_temp_C"].dropna(), bins=24, color="#2c3e50")
axes[0].set_xlabel("test temperature (C)")
axes[0].set_ylabel("specimens")
axes[0].set_title("Test temperature")

frame["tig_variant"].value_counts().plot.barh(ax=axes[1], color="#c0392b")
axes[1].set_xlabel("specimens")
axes[1].set_title("TIG variant")

frame["post_weld_condition"].value_counts().plot.barh(ax=axes[2], color="#16a085")
axes[2].set_xlabel("specimens")
axes[2].set_title("Post-weld condition")

figure.tight_layout()
"""

_WHY_SOME_TARGETS = f"""\
This table is why the modeling pipeline fits some targets and not others. `uts_MPa`
and `elongation_pct` are available on most of the corpus and get the most reliable
cross-validated scores. Curve-derived targets -- uniform strain, fracture stress,
the Hollomon constants -- exist only where a curve was digitized, which caps them at
43 rows from 13 papers; that is still enough for grouped CV, if with wider
uncertainty than the reported targets carry.

`hardness_HV`, by contrast, is not modeled at all, and the reason is a gate rather
than a judgement call: `MIN_GROUPS_FOR_CV = {MIN_GROUPS_FOR_CV}` in
`src.models.scalar`. A target carried by fewer than {MIN_GROUPS_FOR_CV} distinct
papers is refused grouped CV outright, because every fold would then train on a
handful of labs and the resulting score would say more about which paper happened to
get held out than about generalization. `hardness_HV` is the only target that gate
excludes. The cell below prints its paper count beside the gate, and beside the
thinnest target that does clear it, so the comparison sits on the page as measured
numbers rather than as an assertion here.
"""

_AVAILABILITY = """\
from src.features.targets import ALL_TARGETS
from src.models.scalar import MIN_GROUPS_FOR_CV

availability = target_availability(frame)

# The gate is imported, not restated: a target below MIN_GROUPS_FOR_CV distinct
# papers is skipped by src.models.scalar rather than scored.
clears = availability["n_papers"] >= MIN_GROUPS_FOR_CV
print(f"grouped-CV gate: n_papers >= MIN_GROUPS_FOR_CV = {MIN_GROUPS_FOR_CV}")
for _, row in availability[~clears].iterrows():
    print(f"  below the gate: {row['target']} "
          f"({int(row['n_papers'])} papers, {int(row['n_available'])} rows)")
print(f"  fewest papers among targets that clear it: "
      f"{int(availability.loc[clears, 'n_papers'].min())}")
availability
"""

_IMPUTATION_CONVENTION = """\
Two targets in this table are filled where a paper omitted them: yield strength,
imputed from the alloy family's median yield/UTS ratio where only UTS was reported,
and fracture strain, backfilled from reported elongation where no curve exists to
measure uniform and fracture strain directly. Every such fill is paired with a
boolean column, `<field>_is_imputed`, so a reader -- or a scoring routine -- can
always separate what the paper measured from what this project estimated.

Models are trained and scored only on the unfilled column, which carries gaps as
`NaN`; the `_filled` counterpart exists solely for downstream uses, like the
dashboard, that need a complete value at every row. The table below lists every
column carrying at least one imputed row, and what fraction of the corpus that fill
touches.
"""

_MISSINGNESS = """\
provenance = [c for c in frame.columns if c.endswith("_is_imputed")]
imputed = (
    frame[provenance].sum().sort_values(ascending=False)
    .rename("rows_imputed").to_frame()
)
imputed["pct"] = (100 * imputed["rows_imputed"] / len(frame)).round(1)
imputed[imputed["rows_imputed"] > 0]
"""

_CORRELATION_CAVEAT = """\
Read `E_GPa`'s row and column with care: it is not a measured elastic modulus but a
value looked up from alloy family and then temperature-corrected, so wherever it
correlates strongly with strength it is encoding *which alloy, tested at what
temperature* -- not stiffness causing strength. A stainless steel and an aluminium
alloy differ in `E_GPa` for the same reason they differ in `uts_MPa`: they are
different materials, not because one property drives the other.

The SHAP analysis in `reports/final_report.md` hits the same variable for the same
reason -- it tops every global importance ranking there while varying only with
temperature inside a single alloy class -- and carries the identical caveat. Nothing
below should be read as evidence that stiffening a weld raises its strength.
"""

_CORRELATION = """\
numeric = frame.select_dtypes("number")
interesting = [
    "current_A", "voltage_V", "travel_speed_mm_min", "heat_input_kJ_mm",
    "thickness_mm", "n_passes", "test_temp_C", "E_GPa",
    "base_uts_MPa", "uts_MPa", "yield_MPa", "uniform_strain_pct",
]
present = [c for c in interesting if c in numeric.columns]

figure, axis = plt.subplots(figsize=(9, 7.5))
matrix = numeric[present].corr()
image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
axis.set_xticks(range(len(present)))
axis.set_xticklabels(present, rotation=90, fontsize=8)
axis.set_yticks(range(len(present)))
axis.set_yticklabels(present, fontsize=8)
figure.colorbar(image, ax=axis, shrink=0.8)
axis.set_title("Feature and target correlation")
figure.tight_layout()
"""

_WHY_LEAVE_ONE_PAPER_OUT = """\
Several papers below contribute four to six specimens that are all one alloy,
digitized from a single figure that varies one welding parameter -- current, or
test temperature -- across otherwise identical joints. These rows are near-twins:
swap two of them across a random train/test split and the model is scoring itself
against a specimen it has effectively already seen, tested one parameter away from
an example it trained on.

Leave-one-paper-out is the only split that removes an entire paper's twins
together, so every reported score reflects generalization to an unseen experiment
rather than interpolation inside one figure. It is also why per-paper row counts,
not just per-alloy ones, matter for judging how much independent evidence backs a
result.
"""

_GROUPS = """\
per_paper = (
    frame.assign(paper=papers)
    .groupby("paper")
    .agg(rows=("paper", "size"), curves=("curve_file", "count"),
         alloys=("alloy_family", "nunique"))
    .sort_values("rows", ascending=False)
)
print(f"largest single paper contributes {per_paper['rows'].max()} of {len(frame)} rows")
per_paper.head(15)
"""

_COVERAGE_LIMITS = """\
Three limits bound how far this corpus generalizes. First, one paper supplies 50 of
227 rows -- 22 percent -- so any pattern that happens to hold for its single alloy
family can dominate an aggregate metric without being true elsewhere. Second, every
curve-derived target (uniform strain, fracture stress, the Hollomon constants) rests
on 43 curves from just 13 of the 35 papers, so Stage-2 curve reconstruction is
validated against roughly a third of the corpus's papers, not all of it.

Third, the thinnest slices are the narrowest: repair-condition rows (`R1`/`R2`) come
from only 2 papers, and maraging-steel rows from only 2 papers, one of which
supplies both. Conclusions about repaired joints or maraging steel should be read as
single-experiment observations, not corpus-wide findings.
"""

CELLS = [
    ("md", _INTRO),
    ("md", _WHAT_THE_CORPUS_IS),
    ("code", _SETUP),
    ("md", _WHY_PER_PAPER),
    ("code", _COVERAGE),
    ("md", _WHAT_DOMINATES),
    ("code", _TEMPERATURE),
    ("md", _WHY_SOME_TARGETS),
    ("code", _AVAILABILITY),
    ("md", _IMPUTATION_CONVENTION),
    ("code", _MISSINGNESS),
    ("md", _CORRELATION_CAVEAT),
    ("code", _CORRELATION),
    ("md", _WHY_LEAVE_ONE_PAPER_OUT),
    ("code", _GROUPS),
    ("md", _COVERAGE_LIMITS),
]
