"""Which of the requested outputs can actually be recovered, measured at call time.

Two independent lines of evidence, because they answer different questions:

* ``forward_sensitivity`` asks whether the *trained model* responds to a parameter at
  all. If sweeping it across its whole range moves predicted strength by nothing,
  then no search over it can find anything, however good the optimiser.
* ``between_paper_variance_share`` asks whether the *data* could ever have taught it.
  A parameter whose variance lies entirely between papers was never varied inside any
  single study, so nothing in the corpus isolates its effect from everything else that
  differs between two labs.

``PARAMETER_ROLES`` declares what the module does with each one. The declaration is a
design decision and cannot be computed; the evidence for it can, and the tests hold
the two against each other. That is deliberate: when the corpus grows, a parameter
whose role no longer matches its measured signal fails a test rather than sitting
wrong forever. Freezing today's numbers into a docstring would be the weak form of a
hand-edited result -- the same failure ``tests/test_readme.py`` exists to catch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.predictor import CurvePredictor
from src.models.scalar import paper_group

"""Below this, a parameter's effect on predicted strength is indistinguishable from
rounding and searching over it would return an arbitrary value dressed as an answer.
10 MPa is roughly a tenth of the UTS model's own held-out MAE of 101 MPa."""
SIGNAL_THRESHOLD_MPa = 10.0

"""The point the one-at-a-time sweep is taken around. SS304 at mid-range settings:
the best-represented alloy family in the corpus, so the sweep runs through dense data
rather than along an edge where every tree has already saturated."""
BASELINE_CONTEXT = dict(
    alloy_family="SS304",
    tig_variant="standard",
    post_weld_condition="as_welded",
    repair_condition="none",
    test_temp_C=25.0,
    current_A=150.0,
    voltage_V=14.0,
    travel_speed_mm_min=150.0,
    gas_flow_L_min=12.0,
    thickness_mm=6.0,
    bevel_angle_deg=60.0,
    root_gap_mm=1.5,
    n_passes=2,
)

"""Values each parameter is swept through, spanning the range the corpus covers."""
SENSITIVITY_SWEEPS = {
    "current_A": [50.0, 100.0, 150.0, 200.0, 250.0, 300.0, 350.0],
    "voltage_V": [9.0, 12.0, 14.0, 18.0, 22.0, 26.0, 30.0],
    "travel_speed_mm_min": [50.0, 100.0, 150.0, 250.0, 350.0, 450.0, 550.0],
    "root_gap_mm": [0.0, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0],
    "n_passes": [1, 2, 4, 6, 8],
    "bevel_angle_deg": [30.0, 40.0, 50.0, 60.0, 70.0, 75.0],
    "repair_condition": ["none", "R1", "R2"],
    "haz_width_mm": [0.5, 1.5, 3.0, 4.5],
}

"""What the module does with each quantity, and why. ``basis`` is prose; the numbers
beside it in ``identifiability_table`` are measured."""
PARAMETER_ROLES = {
    "current_A": ("searched", "moves predicted strength across its range"),
    "voltage_V": ("searched", "moves predicted strength across its range"),
    "travel_speed_mm_min": ("searched", "moves predicted strength across its range"),
    "root_gap_mm": ("searched", "moves predicted strength across its range"),
    "n_passes": ("searched", "moves predicted strength across its range"),
    "heat_input_kJ_mm": (
        "derived",
        "eta x 0.06 x V x I / v, computed from the searched three so the identity holds",
    ),
    "filler": (
        "lookup",
        "constrained to the fillers observed with that alloy family",
    ),
    "bevel_angle_deg": (
        "user_set",
        "no paper varies it within itself, and the forward model barely responds",
    ),
    "repair_condition": (
        "user_set",
        "3 R1 and 3 R2 rows from 2 papers; the forward model does not respond at all",
    ),
    # Excluded for a different reason from the two above, and the distinction is worth
    # keeping straight. Bevel angle and repair condition are excluded because the model
    # does not respond to them. HAZ width it does respond to -- but the response rests
    # on 16 rows from 7 papers, so 93 % of the corpus is median-imputed for it, and a
    # HAZ width is something measured on a section after welding rather than a number
    # anyone dials in. The search therefore leaves it unset and lets the model impute,
    # exactly as the forward path does when a user does not supply one.
    "haz_width_mm": (
        "not_determinable",
        "an outcome measured after welding, not a setting; reported by 16 rows from "
        "7 papers, so the forward model's response to it rests on a near-empty column",
    ),
}


def forward_sensitivity(
    predictor: CurvePredictor,
    context: dict | None = None,
    sweeps: dict | None = None,
) -> pd.DataFrame:
    """One-at-a-time sweep: how far each parameter moves the forward model's output.

    The swing is max minus min across the swept values, which is the question that
    matters here -- can this parameter reach a different answer at all -- rather than
    a gradient, which would be meaningless for a tree ensemble's piecewise-constant
    response.
    """
    context = dict(BASELINE_CONTEXT if context is None else context)
    sweeps = SENSITIVITY_SWEEPS if sweeps is None else sweeps

    from src.inverse.forward_batch import build_batch, predict_properties

    rows = []
    for name, values in sweeps.items():
        candidates = [{name: value} for value in values]
        base = {key: value for key, value in context.items() if key != name}
        batch = build_batch(predictor, base, candidates)
        properties = predict_properties(predictor, batch)
        rows.append(
            {
                "parameter": name,
                "n_values_swept": len(values),
                "uts_swing_MPa": float(
                    properties["uts_MPa"].max() - properties["uts_MPa"].min()
                ),
                "yield_swing_MPa": float(
                    properties["yield_MPa"].max() - properties["yield_MPa"].min()
                ),
                "elongation_swing_pct": float(
                    properties["elongation_pct"].max()
                    - properties["elongation_pct"].min()
                ),
            }
        )
    return pd.DataFrame(rows)


def between_paper_variance_share(
    frame: pd.DataFrame, parameters: list[str]
) -> pd.DataFrame:
    """What fraction of each parameter's variance lies between papers, not within.

    A share near 1.0 means the parameter is a paper-level constant: every study fixed
    it and reported one value, so the corpus contains no within-study contrast that
    could separate its effect from everything else differing between two labs. That
    is the structural reason the direct inverse regression cannot work, and it is
    measured here rather than asserted.
    """
    papers = paper_group(frame)
    rows = []
    for name in parameters:
        usable = frame[frame[name].notna()]
        if usable.empty:
            rows.append(
                {
                    "parameter": name,
                    "n_rows": 0,
                    "n_papers": 0,
                    "between_paper_share": np.nan,
                    "papers_that_vary_it": 0,
                }
            )
            continue

        group = papers.loc[usable.index]
        values = usable[name].astype(float)
        grand = values.mean()
        means = group.map(values.groupby(group).mean())
        total = float(((values - grand) ** 2).sum())
        between = float(((means - grand) ** 2).sum())
        rows.append(
            {
                "parameter": name,
                "n_rows": int(len(usable)),
                "n_papers": int(group.nunique()),
                "between_paper_share": between / total if total > 0 else np.nan,
                "papers_that_vary_it": int((values.groupby(group).nunique() > 1).sum()),
            }
        )
    return pd.DataFrame(rows)


def identifiability_table(
    predictor: CurvePredictor, frame: pd.DataFrame
) -> pd.DataFrame:
    """The declared role for each output, beside the evidence for it.

    This is what the report prints, what the notebook shows and what the dashboard
    displays beside every recipe, so a user can see which numbers on a recipe card
    were recovered and which were supplied or are simply unavailable.
    """
    sensitivity = forward_sensitivity(predictor).set_index("parameter")
    numeric = [
        name
        for name in PARAMETER_ROLES
        if name in frame.columns and pd.api.types.is_numeric_dtype(frame[name])
    ]
    variance = between_paper_variance_share(frame, numeric).set_index("parameter")

    rows = []
    for name, (role, basis) in PARAMETER_ROLES.items():
        available = (
            frame[name].notna() if name in frame.columns else pd.Series(dtype=bool)
        )
        has_rows = bool(len(available)) and bool(available.any())
        rows.append(
            {
                "parameter": name,
                "role": role,
                "uts_swing_MPa": float(sensitivity["uts_swing_MPa"].get(name, np.nan)),
                "yield_swing_MPa": float(
                    sensitivity["yield_swing_MPa"].get(name, np.nan)
                ),
                "between_paper_share": float(
                    variance["between_paper_share"].get(name, np.nan)
                ),
                "papers_that_vary_it": variance["papers_that_vary_it"].get(name, np.nan),
                "n_rows": int(available.sum()) if len(available) else 0,
                "n_papers": int(paper_group(frame[available]).nunique())
                if has_rows
                else 0,
                "basis": basis,
            }
        )
    return pd.DataFrame(rows)
