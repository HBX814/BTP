"""Cells for 02_curve_conditioning.ipynb."""

_INTRO = """# 2. Curve conditioning

What Stage 0 does to each digitized curve, and the finding that forced its design.
"""

_WHAT_STAGE_0_RECEIVES = """\
Stage 0 receives one CSV per curve in `data/digitized_curves/`, each a plain
`strain_pct, stress_MPa` trace produced by colour-segmentation tracing of a published
figure -- clicking through a scanned or exported plot and reading off pixel
coordinates. That process cannot be used directly as a modeling input.

Three defects are structural, not accidental. Tracing quantizes stress to pixel
rows, so raw traces carry visible staircase noise. The tracer often continues along
the figure's axis after the specimen ruptures, or is stopped short by a legend or
inset, leaving a run of points that is the axis or the frame, not the material. And
papers report stress under different conventions -- true stress vs. engineering
stress -- so traces cannot be compared or stacked until they are unified onto one
convention. `src.curves.clean` runs a fixed pipeline that repairs all three before
anything downstream sees a curve.
"""

_SETUP = """\
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = pd.read_csv("data/curve_cleaning_log.csv")
descriptors = pd.read_csv("data/curve_descriptors.csv")
print(f"{len(log)} curves conditioned")
print(f"{int(log['elastic_reconstructed'].sum())} had an elastic branch reconstructed")
print(f"{int((log['convention'] == 'true_fraction').sum())} were true-stress and were converted")
"""

_EVERY_STEP_IS_LOGGED = """\
Every action Stage 0 takes on every curve is written to
`data/curve_cleaning_log.csv`: how many points were dropped at each step, whether the
elastic branch was rebuilt, which LOWESS bandwidth was chosen, and the resulting
roughness. Nothing here is asserted from memory -- any number in this notebook, or in
the final report, can be traced back through this log to the curve it came from and
the exact transformation that produced it.
"""

_STEPS = """\
counts = log[[
    "n_negative_strain_dropped", "n_duplicate_strain_dropped",
    "n_axis_tail_dropped", "n_rupture_plunge_dropped",
    "n_override_tail_dropped", "n_spikes_dropped",
]].sum().sort_values(ascending=False)

summary = counts.rename("points_removed").to_frame()
summary["curves_affected"] = [
    int((log[c] > 0).sum()) for c in summary.index
]
summary
"""

_THE_COMPLIANCE_FINDING = """\
**The finding that shaped Stage 0.** Across the curves with a measurable elastic
slope, the modulus read directly off the traced figure is a median of just 0.11x the
handbook value for that alloy (computed below). This is not tracing noise: it is
consistent, one-sided, and it is off by an order of magnitude, not a few percent. The
cause is that these papers plot crosshead displacement divided by gauge length, not
strain measured on the specimen -- a signal that includes the load train's own
elastic compliance (grips, fixture, machine frame) stacked in series with the weld.
That compliance dominates the true specimen stiffness, so the apparent initial slope
is fixture behaviour, not material behaviour.

Three consequences follow directly. First, elastic modulus and yield strength are
taken from papers and handbooks rather than measured off the figure. Second, the
predicted curve's elastic branch is drawn analytically from `sigma = E * eps` rather
than learned from these traces. Third, curve error is scored on the plastic region
only (see `src.models.curve`) -- scoring the elastic region would reward a model for
reproducing the compliance artifact, exactly where the physics is clearest that it
should not.
"""

_COMPLIANCE = """\
# The finding that shaped Stage 0: apparent modulus against the handbook value.
usable = descriptors[descriptors["apparent_E_ratio"].notna()]
ratio = usable["apparent_E_ratio"]

print(f"{len(usable)} curves have a measurable elastic slope")
print(f"apparent / handbook modulus: median {ratio.median():.3f}, max {ratio.max():.3f}")
print(f"papers involved: {usable['paper_id'].str.replace(r'_.*', '', regex=True).nunique()}")

figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].hist(ratio, bins=20, color="#c0392b")
axes[0].axvline(1.0, color="#2c3e50", ls="--", lw=2, label="handbook value")
axes[0].set_xlabel("apparent E / handbook E")
axes[0].set_ylabel("curves")
axes[0].legend()
axes[0].set_title("Apparent modulus is far too low")

axes[1].scatter(usable["E_GPa"], usable["apparent_E_GPa"], color="#2c3e50")
limit = float(usable["E_GPa"].max()) * 1.05
axes[1].plot([0, limit], [0, limit], "--", color="#c0392b", label="1:1")
axes[1].set_xlabel("handbook E (GPa)")
axes[1].set_ylabel("apparent E from the figure (GPa)")
axes[1].legend()
axes[1].set_title("Every point sits far below 1:1")

figure.tight_layout()
"""

_WHAT_THE_OVERLAY_SHOWS = """\
The panels below overlay two series per curve: the grey dots are the as-digitized
points, read straight from `data/digitized_curves/` with no conditioning applied,
and the red line is the conditioned curve from `data/curves_clean/`. The raw files
are not all in the same column layout -- 10 of 43 were digitized in true-stress
convention and store `true_strain`/`true_stress_MPa` rather than
`strain_pct`/`stress_MPa` -- so the raw read goes through
`src.curves.conventions.to_engineering_pct`, the same convention-unifying function
Stage 0 itself calls first, before any cleaning happens. The three examples shown
are the curves with the most despiking, so the difference is the most visible here.

The conditioned line is not a smoothed version of the raw points at their own strain
values -- it is a LOWESS fit evaluated on the shared 200-point normalized strain grid
that every cleaned curve in this project lives on (`src.curves.clean.NORMALIZED_GRID`),
which is why it can look shifted relative to the raw scatter near the ends: those
regions get help from an unbiased boundary reference rather than from LOWESS, which
is biased wherever its window becomes one-sided.
"""

_BEFORE_AFTER = """\
# Two of the three examples below are logged in true-stress convention
# (true_strain, true_stress_MPa), not (strain_pct, stress_MPa), so the raw read
# goes through the same convention-unifier the pipeline itself uses rather than
# assuming one column layout.
from src.curves.conventions import to_engineering_pct

examples = log.nlargest(3, "n_spikes_dropped")["name"].tolist()

figure, axes = plt.subplots(1, len(examples), figsize=(5.2 * len(examples), 4))
for axis, name in zip(np.atleast_1d(axes).ravel(), examples):
    raw_df = pd.read_csv(f"data/digitized_curves/{name}")
    raw_strain_pct, raw_stress_MPa, _ = to_engineering_pct(raw_df)
    cleaned = pd.read_csv(f"data/curves_clean/{name}")
    axis.plot(raw_strain_pct, raw_stress_MPa, ".", ms=3,
              color="#bdc3c7", label="as digitized")
    axis.plot(cleaned["strain_pct"], cleaned["stress_MPa"], "-", lw=2,
              color="#c0392b", label="conditioned")
    axis.set_title(name.replace(".csv", ""), fontsize=9)
    axis.set_xlabel("strain (%)")
    axis.set_ylabel("stress (MPa)")
    axis.legend(fontsize=8)
figure.tight_layout()
"""

_SYNTHETIC_NOT_MEASURED = """\
14 of the 43 curves have a trace that begins already inside the plastic region --
the near-vertical elastic rise occupied too few pixel columns to be captured at all.
For those, Stage 0 does not leave a gap: it back-extrapolates the fitted hardening
law down to zero stress and splices in the resulting branch (`rebuild_elastic_branch`
in `src.curves.clean`). Every such curve is flagged with `elastic_reconstructed =
True` in `data/curve_cleaning_log.csv`.

That branch is a physically consistent reconstruction, not a measurement, and it must
never be presented as one. The figure below draws one explicitly in a different
style and labels it `SYNTHETIC` for exactly this reason -- the same distinction the
final predicted curves carry, since their elastic branch is drawn analytically for
every one of the 43 curves, reconstructed or not (see `_THE_COMPLIANCE_FINDING`
above).
"""

_RECONSTRUCTED = """\
# A reconstructed elastic branch, shown as reconstructed.
from src.curves.clean import ELASTIC_GRID_POINTS

flagged = log[log["elastic_reconstructed"]].iloc[0]
name = flagged["name"]
cleaned = pd.read_csv(f"data/curves_clean/{name}")

# The reconstructed span is exactly the grid's elastic block, not a guess: the
# normalized grid devotes its first ELASTIC_GRID_POINTS points to that region.
mask = cleaned.index < ELASTIC_GRID_POINTS

figure, axis = plt.subplots(figsize=(7, 5))
axis.plot(cleaned["strain_pct"], cleaned["stress_MPa"], "-", lw=2,
          color="#2c3e50", label="conditioned curve")
axis.plot(cleaned.loc[mask, "strain_pct"], cleaned.loc[mask, "stress_MPa"],
          "-", lw=4, alpha=0.5, color="#c0392b",
          label="SYNTHETIC: reconstructed, not measured")
axis.set_xlabel("strain (%)")
axis.set_ylabel("stress (MPa)")
axis.set_title(f"{name.replace('.csv', '')} -- elastic branch is analytic")
axis.legend()
figure.tight_layout()
"""

_ACCEPTANCE_MEASURES = """\
Two measures decide whether a conditioned curve is accepted as-is. Roughness is the
RMS second difference of the interior plastic region, normalized by peak stress
(`curve_roughness` in `src.curves.clean`); Stage 0 widens its LOWESS bandwidth until
this falls under a target of 0.0015, an order of magnitude below the ~0.010 a raw
trace typically carries. Peak-stress error compares the traced maximum against the
paper's own reported UTS -- a curve is not the only measurement a paper gives of
itself, and the two should agree.

Neither measure is enforced by discarding curves that fail it; both are logged so a
disagreement is visible rather than silently accepted.
"""

_QUALITY = """\
quality = pd.DataFrame({
    "roughness": log["roughness"],
    "peak_error_pct": 100 * (log["peak_stress_MPa"] - log["reported_uts_MPa"]).abs()
                      / log["reported_uts_MPa"],
})
print(quality.describe().round(4))
print()

# The heading is computed, not asserted: only one of the 43 curves is actually over
# the 5 % threshold, so labelling three rows as though they all cleared it would be
# a claim this cell's own output contradicts.
PEAK_ERROR_THRESHOLD_PCT = 5.0
over_threshold = quality["peak_error_pct"] > PEAK_ERROR_THRESHOLD_PCT
print(f"curves whose traced peak is more than {PEAK_ERROR_THRESHOLD_PCT:g} % from "
      f"the reported UTS: {int(over_threshold.sum())} of {len(log)}")
print("the three largest disagreements between traced peak and reported UTS:")
log.assign(err=quality["peak_error_pct"]).nlargest(3, "err")[
    ["name", "peak_stress_MPa", "reported_uts_MPa", "err"]
]
"""

_THE_UNRESOLVED_CASE = """\
`rhode2024_fig6a_cr` is the largest disagreement in that table: its traced peak sits
about 10 % below its own paper's reported UTS. That gap is left as a flag in the
cleaning log rather than corrected, because there is no principled way to decide
whether the figure under-traces, the reported value is rounded from a different
specimen, or both -- adjusting the curve to match the reported number would just
substitute one assumption for another and hide the disagreement instead of recording
it.
"""

CELLS = [
    ("md", _INTRO),
    ("md", _WHAT_STAGE_0_RECEIVES),
    ("code", _SETUP),
    ("md", _EVERY_STEP_IS_LOGGED),
    ("code", _STEPS),
    ("md", _THE_COMPLIANCE_FINDING),
    ("code", _COMPLIANCE),
    ("md", _WHAT_THE_OVERLAY_SHOWS),
    ("code", _BEFORE_AFTER),
    ("md", _SYNTHETIC_NOT_MEASURED),
    ("code", _RECONSTRUCTED),
    ("md", _ACCEPTANCE_MEASURES),
    ("code", _QUALITY),
    ("md", _THE_UNRESOLVED_CASE),
]
