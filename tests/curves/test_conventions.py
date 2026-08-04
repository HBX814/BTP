import numpy as np
import pandas as pd
import pytest

from src.curves.conventions import (
    CONVENTION_ENGINEERING,
    CONVENTION_TRUE,
    detect_convention,
    to_engineering_pct,
    true_to_engineering,
)


def test_detects_engineering_columns():
    df = pd.DataFrame({"strain_pct": [0.0, 1.0], "stress_MPa": [0.0, 200.0]})
    assert detect_convention(df) == CONVENTION_ENGINEERING


def test_detects_true_columns():
    df = pd.DataFrame({"true_strain": [0.0, 0.01], "true_stress_MPa": [0.0, 202.0]})
    assert detect_convention(df) == CONVENTION_TRUE


def test_unknown_columns_rejected():
    df = pd.DataFrame({"x": [0.0], "y": [0.0]})
    with pytest.raises(ValueError, match="Unrecognized curve columns"):
        detect_convention(df)


def test_true_to_engineering_round_trips_a_known_engineering_curve():
    # Build an engineering curve, convert it forward to true, then invert.
    engineering_strain = np.array([0.0, 0.02, 0.10, 0.25])
    engineering_stress = np.array([0.0, 250.0, 400.0, 430.0])

    true_strain = np.log1p(engineering_strain)
    true_stress = engineering_stress * (1.0 + engineering_strain)

    strain_pct, stress = true_to_engineering(true_strain, true_stress)

    np.testing.assert_allclose(strain_pct, engineering_strain * 100.0, atol=1e-9)
    np.testing.assert_allclose(stress, engineering_stress, atol=1e-9)


def test_to_engineering_pct_passes_engineering_through_unchanged():
    df = pd.DataFrame({"strain_pct": [0.0, 5.0], "stress_MPa": [0.0, 300.0]})
    strain, stress, convention = to_engineering_pct(df)
    assert convention == CONVENTION_ENGINEERING
    np.testing.assert_allclose(strain, [0.0, 5.0])
    np.testing.assert_allclose(stress, [0.0, 300.0])


def test_to_engineering_pct_converts_true_fraction_to_percent():
    df = pd.DataFrame({"true_strain": [0.0, 0.1], "true_stress_MPa": [0.0, 220.0]})
    strain, stress, convention = to_engineering_pct(df)
    assert convention == CONVENTION_TRUE
    # exp(0.1) - 1 = 0.10517 -> 10.517 %
    np.testing.assert_allclose(strain, [0.0, 10.5170918], atol=1e-6)
    np.testing.assert_allclose(stress, [0.0, 220.0 * np.exp(-0.1)], atol=1e-9)
