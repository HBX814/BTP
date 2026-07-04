def compute_heat_input_kj_mm(
    voltage_V: float,
    current_A: float,
    travel_speed_mm_min: float,
    efficiency: float = 0.6,
) -> float:
    return (efficiency * voltage_V * current_A * 60) / (travel_speed_mm_min * 1000)
