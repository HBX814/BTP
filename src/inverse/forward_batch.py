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

# The fields a candidate may set. Everything else on the row comes from the context.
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
    """
    if not candidates:
        raise ValueError("no candidates: refusing to build an empty batch")

    template = predictor.build_input_row(**context)
    batch = pd.concat([template] * len(candidates), ignore_index=True)

    for name in CANDIDATE_FIELDS:
        if any(name in candidate for candidate in candidates):
            batch[name] = [candidate.get(name) for candidate in candidates]

    batch["heat_input_kJ_mm"] = [
        compute_heat_input_kj_mm(
            voltage_V=float(voltage),
            current_A=float(current),
            travel_speed_mm_min=float(speed),
        )
        for voltage, current, speed in zip(
            batch["voltage_V"], batch["current_A"], batch["travel_speed_mm_min"]
        )
    ]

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
