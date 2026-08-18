"""Evaluate the forward model on a whole population at once.

NSGA-II at population 60 over 60 generations is 3600 forward evaluations. Calling
``CurvePredictor.predict`` per candidate builds 3600 one-row DataFrames and makes
10800 scikit-learn ``predict`` calls, which takes tens of seconds -- long enough that
the dashboard would be unusable. Evaluating a generation in one call per model makes
it 180 calls on 60-row frames instead.

That is the only reason this module exists, and it carries a real risk: the indirect
route (``joint_efficiency x base_uts``) is reimplemented here, so a change to
``predict_anchors`` could leave two forward models that quietly disagree, with the
search optimising against the wrong one. ``tests/inverse/test_forward_batch.py``
asserts row-by-row equality with ``predict_anchors`` so that cannot happen silently.

The context row is built once, not per candidate: ``build_input_row`` performs a
materials lookup and a modulus temperature correction that depend only on the fixed
context, so repeating them per candidate would be the same work 3600 times.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.heat_input import compute_heat_input_kj_mm
from src.models.curve import UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.predictor import CurvePredictor

# In the order the recipe card and the objective read them.
PROPERTY_COLUMNS = ["yield_MPa", "uts_MPa", "uniform_strain_pct", "elongation_pct"]

"""The fields the *search* varies. Documentation, not a filter: ``build_batch``
applies whatever a candidate sets.

It was a filter once, and that was a bug with real consequences. ``forward_sensitivity``
sweeps parameters the search does not touch -- that is its whole purpose, since it has
to measure the ones excluded for carrying no signal -- and every such sweep silently
did nothing, reporting a 0.0 swing for ``bevel_angle_deg`` and ``haz_width_mm``
because the swept value was dropped on the way into the batch. A module whose job is
to measure identifiability was reporting that a parameter had no effect when it had
never been varied.
"""
CANDIDATE_FIELDS = [
    "current_A",
    "voltage_V",
    "travel_speed_mm_min",
    "root_gap_mm",
    "n_passes",
    "filler",
]


def build_batch(
    predictor: CurvePredictor, context: dict, candidates: list[dict]
) -> pd.DataFrame:
    """One model-ready row per candidate, sharing the context's looked-up constants.

    Heat input is recomputed from each candidate's own voltage, current and travel
    speed rather than copied from the template, so the identity holds for every row.

    Any field a candidate carries is applied, and a field the model row does not have
    raises rather than being ignored -- a silently dropped override is indistinguishable
    from a parameter that genuinely does nothing, which is precisely the conclusion
    this module's callers draw from a flat response.
    """
    if not candidates:
        raise ValueError("no candidates: refusing to build an empty batch")

    template = predictor.build_input_row(**context)
    batch = pd.concat([template] * len(candidates), ignore_index=True)

    overridden = {key for candidate in candidates for key in candidate}
    unknown = overridden - set(batch.columns)
    if unknown:
        raise KeyError(
            f"candidates set columns the model row does not have: {sorted(unknown)}"
        )

    # Candidates that omit a field keep the template's value for it, rather than
    # having it overwritten with None by their siblings that do set it.
    defaults = template.iloc[0]
    for name in sorted(overridden):
        batch[name] = [
            candidate.get(name, defaults[name]) for candidate in candidates
        ]

    # Left as None where any of the three is missing or the speed is zero, exactly as
    # build_input_row leaves it, so the model imputes rather than the batch raising.
    # A caller sweeping some *other* parameter need not supply a full process recipe.
    heat_inputs = []
    for voltage, current, speed in zip(
        batch["voltage_V"], batch["current_A"], batch["travel_speed_mm_min"]
    ):
        if any(value is None or pd.isna(value) for value in (voltage, current, speed)):
            heat_inputs.append(None)
        elif float(speed) == 0.0:
            heat_inputs.append(None)
        else:
            heat_inputs.append(
                compute_heat_input_kj_mm(
                    voltage_V=float(voltage),
                    current_A=float(current),
                    travel_speed_mm_min=float(speed),
                )
            )
    batch["heat_input_kJ_mm"] = heat_inputs

    batch.attrs["warnings"] = list(template.attrs.get("warnings", []))
    return batch


def predict_properties(predictor: CurvePredictor, batch: pd.DataFrame) -> pd.DataFrame:
    """The three predicted properties for every row, plus elongation.

    Mirrors ``CurvePredictor.predict_anchors``: each fitted pipeline predicts its own
    target, and an indirect route is multiplied back by its scale column. Elongation
    is the *fracture* strain, derived from uniform strain by the same constant the
    forward pipeline uses, because that is the quantity a tensile report calls
    elongation.
    """
    values: dict[str, np.ndarray] = {}
    for target, (route, pipeline, scale_column) in predictor.pipelines.items():
        predicted = np.asarray(pipeline.predict(batch), dtype=float)
        if route == "indirect":
            predicted = predicted * batch[scale_column].to_numpy(dtype=float)
        values[target] = predicted

    frame = pd.DataFrame(
        {
            "yield_MPa": values["yield_MPa"],
            "uts_MPa": values["uts_MPa"],
            "uniform_strain_pct": values["uniform_strain_pct"],
        },
        index=batch.index,
    )
    frame["elongation_pct"] = (
        frame["uniform_strain_pct"] / UNIFORM_TO_FRACTURE_STRAIN_RATIO
    )
    return frame[PROPERTY_COLUMNS]
