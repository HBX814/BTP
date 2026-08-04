"""End-to-end prediction: welding parameters in, stress-strain curve out.

Wires the stages together in the order of the reference architecture:

    input data -> ML models -> predicted properties -> curve model -> curve

Stage 1 predicts the five anchors, Stage 3 refines them with NSGA-II if they are
mutually inconsistent, and Stage 2 builds the curve. K and n are then solved in
closed form from the final anchors rather than predicted, because direct regression
on them failed under grouped CV (n: R2 = -0.414, K: -0.052).

Models are fitted once and cached, since the dashboard calls this per interaction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from src.features.materials_reference import load_materials_reference
from src.features.targets import build_modeling_table
from src.features.temperature import modulus_at_temperature
from src.models.curve import (
    CurveAnchors,
    PredictedCurve,
    analytic_curve,
    hollomon_from_anchors,
    ramberg_osgood_exponent,
)
from src.models.curve_bakeoff import ANCHOR_MODELS
from src.models.nsga_refine import RefinementResult, physics_violation, refine_anchors
from src.models.scalar import INDIRECT_ROUTES, make_pipeline

MATERIALS_REFERENCE_PATH = "data/materials_reference.csv"

"""Median of ``eps_u / eps_f`` across the 43 measured curves.

Uniform and fracture strain are *not* predicted independently. Doing so violated the
required ordering ``eps_u < eps_f`` on 20 of 43 rows -- 47 percent -- because two
unconstrained regressions have nothing to tie them together; the curve then had no
necking branch at all, and NSGA-II was left repairing an inconsistency that need not
have existed.

Deriving one from the other through this ratio removes that failure by construction,
and measured under grouped CV it is also *more* accurate, not a trade:

    fracture strain   direct 0.340  ->  derived from eps_u / 0.811   0.387
    uniform strain    direct 0.318  ->  derived from eps_f x 0.811   0.338

The ratio itself is deliberately a constant. Regressing it scored worse than its own
mean under grouped CV (best model R2 = -0.337 against a -0.112 floor), so the median
is the best available estimator, and it is bounded in (0, 1] which is exactly the
constraint needed.
"""
UNIFORM_TO_FRACTURE_STRAIN_RATIO = 0.811


@dataclass
class Prediction:
    """Everything the dashboard needs for one set of welding parameters."""

    curve: PredictedCurve
    anchors: CurveAnchors
    scalars: dict
    refinement: Optional[RefinementResult] = None
    warnings: list = field(default_factory=list)

    def scalar_table(self) -> pd.DataFrame:
        """The nine reported properties, in the reference architecture's order."""
        rows = [
            ("Elastic modulus E", self.scalars["E_GPa"], "GPa"),
            ("Yield strength sigma_y", self.scalars["yield_MPa"], "MPa"),
            ("Yield strain eps_y", self.scalars["yield_strain_pct"], "%"),
            ("Ultimate strength sigma_u", self.scalars["uts_MPa"], "MPa"),
            ("Uniform strain eps_u", self.scalars["uniform_strain_pct"], "%"),
            ("Fracture strength sigma_f", self.scalars["fracture_MPa"], "MPa"),
            ("Fracture strain eps_f", self.scalars["fracture_strain_pct"], "%"),
            ("Ramberg-Osgood K", self.scalars["hollomon_K"], "MPa"),
            ("Ramberg-Osgood n", self.scalars["hollomon_n"], "-"),
            ("Toughness", self.scalars["toughness_MJ_m3"], "MJ/m3"),
            ("Joint efficiency (UTS)", self.scalars["joint_efficiency_uts"], "-"),
        ]
        return pd.DataFrame(rows, columns=["Property", "Value", "Unit"]).round(3)


class CurvePredictor:
    """Predicts curves from the trained anchor models.

    Persisted models are loaded when available and only fitted as a fallback. That
    matters for the dashboard, which would otherwise refit every model on each
    startup, and it means a shipped prediction comes from a specific saved artifact
    traceable to the data it was trained on rather than from whatever the table
    happened to contain at import time.
    """

    def __init__(
        self, frame: Optional[pd.DataFrame] = None, use_saved: bool = True
    ):
        # output_path=None: the predictor only needs the table in memory. Writing it
        # back on every construction meant every dashboard launch rewrote a 90 kB CSV
        # into the project directory, which on a OneDrive-synced path can block for a
        # long time behind the sync filter.
        self.frame = (
            build_modeling_table(output_path=None) if frame is None else frame
        )
        self.reference = load_materials_reference(MATERIALS_REFERENCE_PATH)
        self.pipelines: dict = {}
        self.manifest: Optional[dict] = None
        self.loaded_from_disk = False

        if use_saved and frame is None:
            from src.models.train import load_saved_models

            saved = load_saved_models()
            if saved is not None:
                self.pipelines = saved["pipelines"]
                self.manifest = saved["manifest"]
                self.loaded_from_disk = True
                return

        self._fit_anchor_models()

    def _fit_anchor_models(self) -> None:
        # fracture_strain_pct is derived from uniform_strain_pct, not fitted.
        for target, model_name in ANCHOR_MODELS.items():
            if target == "fracture_strain_pct":
                continue
            if target in INDIRECT_ROUTES:
                ratio_target, scale_column = INDIRECT_ROUTES[target]
                usable = self.frame[
                    self.frame[ratio_target].notna() & self.frame[scale_column].notna()
                ]
                if len(usable) >= 10:
                    pipeline = make_pipeline(model_name, ratio_target)
                    pipeline.fit(usable, usable[ratio_target].to_numpy(dtype=float))
                    self.pipelines[target] = ("indirect", pipeline, scale_column)
                    continue

            usable = self.frame[self.frame[target].notna()]
            pipeline = make_pipeline(model_name, target)
            pipeline.fit(usable, usable[target].to_numpy(dtype=float))
            self.pipelines[target] = ("direct", pipeline, None)

    def alloy_families(self) -> list[str]:
        return sorted(self.frame["alloy_family"].dropna().unique().tolist())

    def _category_options(self, column: str) -> list[str]:
        return sorted(self.frame[column].dropna().astype(str).unique().tolist())

    def input_options(self) -> dict:
        return {
            "alloy_family": self.alloy_families(),
            "tig_variant": self._category_options("tig_variant"),
            "filler": self._category_options("filler"),
            "electrode": self._category_options("electrode"),
            "repair_condition": self._category_options("repair_condition"),
            "post_weld_condition": self._category_options("post_weld_condition"),
        }

    def build_input_row(self, **kwargs) -> pd.DataFrame:
        """Assemble one model-ready row, filling material constants from the reference.

        The user supplies process and geometry; alloy constants and parent-metal
        strengths are looked up, and the modulus is knocked down to the test
        temperature, so a dashboard user never has to know them.
        """
        alloy_family = kwargs.get("alloy_family")
        entry = self.reference.get(alloy_family, {})
        temperature = float(kwargs.get("test_temp_C", 25.0))

        E_room = entry.get("E_GPa")
        warnings: list[str] = []
        if E_room is None:
            E_room = float(self.frame["E_GPa"].median())
            warnings.append(f"no reference modulus for {alloy_family}; used dataset median")

        try:
            E = modulus_at_temperature(E_room, temperature, alloy_family or "SS304")
        except ValueError as error:
            E = E_room
            warnings.append(str(error))

        row = {
            "paper_id": "user_input",
            "alloy_family": alloy_family,
            "base_alloy": alloy_family,
            "tig_variant": kwargs.get("tig_variant", "standard"),
            "filler": kwargs.get("filler"),
            "electrode": kwargs.get("electrode"),
            "repair_condition": kwargs.get("repair_condition", "none"),
            "post_weld_condition": kwargs.get("post_weld_condition", "as_welded"),
            "current_A": kwargs.get("current_A"),
            "voltage_V": kwargs.get("voltage_V"),
            "travel_speed_mm_min": kwargs.get("travel_speed_mm_min"),
            "gas_flow_L_min": kwargs.get("gas_flow_L_min"),
            "thickness_mm": kwargs.get("thickness_mm"),
            "bevel_angle_deg": kwargs.get("bevel_angle_deg"),
            "root_gap_mm": kwargs.get("root_gap_mm"),
            "n_passes": kwargs.get("n_passes"),
            "haz_width_mm": kwargs.get("haz_width_mm"),
            "test_temp_C": temperature,
            "E_GPa": E,
            "poisson_ratio": entry.get("poisson_ratio"),
            "density_kg_m3": entry.get("density_kg_m3"),
            "base_uts_MPa": entry.get("base_uts_MPa"),
            "base_yield_MPa": entry.get("base_yield_MPa"),
            "base_elongation_pct": entry.get("base_elongation_pct"),
        }

        heat_input = kwargs.get("heat_input_kJ_mm")
        if heat_input is None and all(
            row.get(k) for k in ("voltage_V", "current_A", "travel_speed_mm_min")
        ):
            from src.features.heat_input import compute_heat_input_kj_mm

            heat_input = compute_heat_input_kj_mm(
                voltage_V=row["voltage_V"],
                current_A=row["current_A"],
                travel_speed_mm_min=row["travel_speed_mm_min"],
            )
        row["heat_input_kJ_mm"] = heat_input

        frame = pd.DataFrame([row])
        frame.attrs["warnings"] = warnings
        return frame

    def predict_anchors(self, row: pd.DataFrame) -> CurveAnchors:
        values = {}
        for target, (route, pipeline, scale_column) in self.pipelines.items():
            predicted = float(pipeline.predict(row)[0])
            if route == "indirect":
                scale = row[scale_column].to_numpy(dtype=float)[0]
                predicted *= scale
            values[target] = predicted

        # Derived, so eps_u < eps_f holds by construction rather than by luck.
        uniform_strain = values["uniform_strain_pct"]
        fracture_strain = uniform_strain / UNIFORM_TO_FRACTURE_STRAIN_RATIO

        return CurveAnchors(
            E_GPa=float(row["E_GPa"].iloc[0]),
            yield_MPa=values["yield_MPa"],
            uts_MPa=values["uts_MPa"],
            uniform_strain_pct=uniform_strain,
            fracture_MPa=values["fracture_MPa"],
            fracture_strain_pct=fracture_strain,
        )

    def predict(self, refine: bool = True, **kwargs) -> Prediction:
        """Full pipeline for one set of welding parameters."""
        row = self.build_input_row(**kwargs)
        warnings = list(row.attrs.get("warnings", []))

        raw_anchors = self.predict_anchors(row)

        refinement = None
        anchors = raw_anchors.validate()
        if refine:
            violation = physics_violation(raw_anchors)
            if violation > 1e-6:
                refinement = refine_anchors(raw_anchors)
                anchors = refinement.anchors
                warnings.append(
                    "Stage-1 anchors were mutually inconsistent; NSGA-II refined them "
                    f"({refinement.reason})."
                )

        curve = analytic_curve(anchors)
        K, n = hollomon_from_anchors(anchors)

        base_uts = row["base_uts_MPa"].to_numpy(dtype=float)[0]
        scalars = {
            "E_GPa": anchors.E_GPa,
            "yield_MPa": anchors.yield_MPa,
            "yield_strain_pct": anchors.yield_strain_pct(),
            "uts_MPa": anchors.uts_MPa,
            "uniform_strain_pct": anchors.uniform_strain_pct,
            "fracture_MPa": anchors.fracture_MPa,
            "fracture_strain_pct": anchors.fracture_strain_pct,
            "hollomon_K": K,
            "hollomon_n": n,
            "ramberg_osgood_m": ramberg_osgood_exponent(anchors),
            "toughness_MJ_m3": float(
                np.trapezoid(curve.stress_MPa, curve.strain_pct / 100.0)
            ),
            "joint_efficiency_uts": (
                anchors.uts_MPa / base_uts if base_uts and np.isfinite(base_uts) else np.nan
            ),
        }

        return Prediction(
            curve=curve,
            anchors=anchors,
            scalars=scalars,
            refinement=refinement,
            warnings=warnings,
        )
