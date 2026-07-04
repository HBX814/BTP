import cv2
import numpy as np
import pandas as pd


def _pixel_to_data(pixel: float, pixel_range: tuple[float, float], value_range: tuple[float, float]) -> float:
    p0, p1 = pixel_range
    v0, v1 = value_range
    return v0 + (pixel - p0) * (v1 - v0) / (p1 - p0)


def digitize_curve(
    image_path: str,
    x_axis_pixels: tuple[float, float],
    x_axis_values: tuple[float, float],
    y_axis_pixels: tuple[float, float],
    y_axis_values: tuple[float, float],
    curve_color_bgr: tuple[int, int, int],
    color_tolerance: int = 30,
) -> pd.DataFrame:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image at {image_path}")

    color = np.array(curve_color_bgr, dtype=np.int16)
    diff = np.abs(image.astype(np.int16) - color)
    mask = np.all(diff <= color_tolerance, axis=-1)

    pixel_ys, pixel_xs = np.nonzero(mask)
    if len(pixel_xs) == 0:
        raise ValueError("No pixels matched curve_color_bgr within color_tolerance")

    points = {}
    for px, py in zip(pixel_xs, pixel_ys):
        points.setdefault(px, []).append(py)

    records = []
    for px, py_list in points.items():
        py_mean = sum(py_list) / len(py_list)
        x_val = _pixel_to_data(px, x_axis_pixels, x_axis_values)
        y_val = _pixel_to_data(py_mean, y_axis_pixels, y_axis_values)
        records.append((x_val, y_val))

    df = pd.DataFrame(records, columns=["x_value", "y_value"]).sort_values("x_value")
    return df.reset_index(drop=True)
