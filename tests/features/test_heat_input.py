import pytest

from src.features.heat_input import compute_heat_input_kj_mm


def test_known_values_match_hand_calculation():
    # Q = (eta * V * I * 60) / (v[mm/min] * 1000)
    result = compute_heat_input_kj_mm(voltage_V=18, current_A=300, travel_speed_mm_min=180)
    assert result == pytest.approx(1.08, rel=1e-3)


def test_default_efficiency_is_point_six():
    with_default = compute_heat_input_kj_mm(voltage_V=10, current_A=100, travel_speed_mm_min=120)
    with_explicit = compute_heat_input_kj_mm(voltage_V=10, current_A=100,
                                              travel_speed_mm_min=120, efficiency=0.6)
    assert with_default == pytest.approx(with_explicit)


def test_higher_travel_speed_lowers_heat_input():
    slow = compute_heat_input_kj_mm(voltage_V=15, current_A=200, travel_speed_mm_min=100)
    fast = compute_heat_input_kj_mm(voltage_V=15, current_A=200, travel_speed_mm_min=300)
    assert fast < slow
