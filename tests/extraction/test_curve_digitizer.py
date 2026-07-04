import pytest
from PIL import Image, ImageDraw

from src.extraction.curve_digitizer import digitize_curve


@pytest.fixture
def synthetic_line_image(tmp_path):
    # 300x300 white canvas; axis origin at pixel (50,250), axis end at pixel (250,50).
    # Calibrated so pixel (50,250) = data (0,0) and pixel (250,50) = data (10,100),
    # i.e. the drawn line represents y = 10*x.
    img = Image.new("RGB", (300, 300), "white")
    draw = ImageDraw.Draw(img)
    draw.line([(50, 250), (250, 50)], fill=(255, 0, 0), width=3)
    path = tmp_path / "synthetic_line.png"
    img.save(path)
    return str(path)


def test_digitize_curve_recovers_linear_relationship(synthetic_line_image):
    df = digitize_curve(
        image_path=synthetic_line_image,
        x_axis_pixels=(50, 250),
        x_axis_values=(0, 10),
        y_axis_pixels=(250, 50),
        y_axis_values=(0, 100),
        curve_color_bgr=(0, 0, 255),  # red in BGR (OpenCV loads as BGR)
    )

    assert len(df) > 10
    assert df["x_value"].is_monotonic_increasing
    for _, row in df.iterrows():
        assert row["y_value"] == pytest.approx(10 * row["x_value"], abs=5)


def test_digitize_curve_raises_file_not_found_for_bad_path():
    with pytest.raises(FileNotFoundError):
        digitize_curve(
            image_path="this/path/does/not/exist.png",
            x_axis_pixels=(50, 250),
            x_axis_values=(0, 10),
            y_axis_pixels=(250, 50),
            y_axis_values=(0, 100),
            curve_color_bgr=(0, 0, 255),
        )


def test_digitize_curve_raises_value_error_when_no_color_match(synthetic_line_image):
    with pytest.raises(ValueError):
        digitize_curve(
            image_path=synthetic_line_image,
            x_axis_pixels=(50, 250),
            x_axis_values=(0, 10),
            y_axis_pixels=(250, 50),
            y_axis_values=(0, 100),
            curve_color_bgr=(0, 255, 0),  # green -- the fixture only draws a red line
            color_tolerance=5,
        )
