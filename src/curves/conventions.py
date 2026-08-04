"""Detect and unify the stress-strain conventions used by the digitized curves.

Two conventions appear in `data/digitized_curves/`:

* ``strain_pct`` / ``stress_MPa`` -- engineering stress vs engineering strain in
  percent. 33 of 43 curves.
* ``true_strain`` / ``true_stress_MPa`` -- true (logarithmic) strain as a
  fraction and true stress. 10 of 43 curves (pan2022, pan2023b).

The project standard is engineering stress vs engineering strain in percent,
because the target curve shape has a post-UTS descending branch to a fracture
point, which only exists in engineering coordinates.

The true->engineering inversion is exact rather than approximate: the source
papers produced their true-stress curves from engineering test data via
``sigma_t = sigma_e (1 + e)`` and ``eps_t = ln(1 + e)``, so inverting those same
relations recovers the original engineering curve, including past necking where a
forward conversion would not be valid.
"""

from typing import Tuple

import numpy as np
import pandas as pd

ENGINEERING_COLUMNS = ("strain_pct", "stress_MPa")
TRUE_COLUMNS = ("true_strain", "true_stress_MPa")

CONVENTION_ENGINEERING = "engineering_pct"
CONVENTION_TRUE = "true_fraction"


def detect_convention(df: pd.DataFrame) -> str:
    """Return the convention name for a raw digitized-curve DataFrame."""
    columns = tuple(df.columns)
    if columns[:2] == ENGINEERING_COLUMNS:
        return CONVENTION_ENGINEERING
    if columns[:2] == TRUE_COLUMNS:
        return CONVENTION_TRUE
    raise ValueError(
        f"Unrecognized curve columns {columns!r}; expected {ENGINEERING_COLUMNS} "
        f"or {TRUE_COLUMNS}"
    )


def true_to_engineering(
    true_strain: np.ndarray, true_stress_MPa: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Invert true stress-strain back to engineering, exactly.

    eps_t = ln(1 + e)  =>  e = exp(eps_t) - 1
    sigma_t = sigma_e (1 + e)  =>  sigma_e = sigma_t / (1 + e) = sigma_t exp(-eps_t)
    """
    engineering_strain = np.expm1(true_strain)
    engineering_stress = true_stress_MPa * np.exp(-true_strain)
    return engineering_strain * 100.0, engineering_stress


def to_engineering_pct(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, str]:
    """Return ``(strain_pct, stress_MPa, convention)`` for any raw curve file."""
    convention = detect_convention(df)
    first = df.iloc[:, 0].to_numpy(dtype=float)
    second = df.iloc[:, 1].to_numpy(dtype=float)

    if convention == CONVENTION_ENGINEERING:
        return first, second, convention
    strain_pct, stress_MPa = true_to_engineering(first, second)
    return strain_pct, stress_MPa, convention
