"""Normalize reported scalar strengths to the engineering convention.

The digitized curves were not the only place where stress conventions were mixed.
The reported ``yield_MPa`` and ``uts_MPa`` values for Pan et al. 2022 and Pan et
al. 2023 are **true** stresses, matching the true stress-strain figures those
papers plot. Verified against the raw traces: the reported UTS reproduces the raw
true-stress peak to within 1.2 percent on all ten specimens (ratios 0.988-1.006),
whereas the engineering peak of the same curve sits 10-16 percent lower.

Left uncorrected, the ``uts_MPa`` column would carry engineering values for 33
curves and true values for 10, so a model would be regressing on a target whose
definition changes between papers. Because true stress exceeds engineering stress
by a factor of ``1 + e``, the error is not noise -- it is a systematic upward bias
concentrated in the aluminium T-joint rows.

Conversion uses the strain at which the reported value occurs on that specimen's
own raw true-stress trace:

    sigma_eng = sigma_true * exp(-eps_true)

which is exact, being the inverse of the relation the authors used to build the
figure.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

# Papers whose reported scalar strengths are true stresses. Extend only with
# evidence: compare the reported UTS against the raw trace's peak in both
# conventions, as documented in this module's docstring.
TRUE_STRESS_PAPER_PREFIXES = ("pan2022", "pan2023b")


def reported_scalars_are_true_stress(paper_id: str) -> bool:
    return paper_id.startswith(TRUE_STRESS_PAPER_PREFIXES)


def _true_columns(raw_curve: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return (
        raw_curve.iloc[:, 0].to_numpy(dtype=float),
        raw_curve.iloc[:, 1].to_numpy(dtype=float),
    )


def true_to_engineering_at_peak(raw_curve: pd.DataFrame, value_MPa: float) -> float:
    """Convert a reported true UTS using the strain at the trace's peak."""
    true_strain, true_stress = _true_columns(raw_curve)
    peak = int(np.argmax(true_stress))
    return float(value_MPa * np.exp(-true_strain[peak]))


def true_to_engineering_at_first_crossing(
    raw_curve: pd.DataFrame, value_MPa: float
) -> Optional[float]:
    """Convert a reported true yield stress using where the trace first reaches it.

    Returns ``None`` when the trace never reaches the value, which would mean the
    reported number and the plotted curve describe different specimens.
    """
    true_strain, true_stress = _true_columns(raw_curve)
    reached = np.flatnonzero(true_stress >= value_MPa)
    if reached.size == 0:
        return None
    return float(value_MPa * np.exp(-true_strain[reached[0]]))


def normalize_reported_stresses(
    specimen: dict, raw_curve: Optional[pd.DataFrame]
) -> tuple[dict, list[str]]:
    """Return ``(specimen, converted_field_names)`` in engineering convention.

    A specimen from a non-true-stress paper, or one without a raw curve to supply
    the strain, is returned unchanged.
    """
    if not reported_scalars_are_true_stress(specimen["paper_id"]):
        return specimen, []
    if raw_curve is None or raw_curve.empty:
        return specimen, []

    updated = dict(specimen)
    converted = []

    uts = updated.get("uts_MPa")
    if uts is not None and np.isfinite(uts):
        updated["uts_MPa"] = true_to_engineering_at_peak(raw_curve, float(uts))
        converted.append("uts_MPa")

    yield_stress = updated.get("yield_MPa")
    if yield_stress is not None and np.isfinite(yield_stress):
        engineering_yield = true_to_engineering_at_first_crossing(
            raw_curve, float(yield_stress)
        )
        if engineering_yield is not None:
            updated["yield_MPa"] = engineering_yield
            converted.append("yield_MPa")

    return updated, converted
