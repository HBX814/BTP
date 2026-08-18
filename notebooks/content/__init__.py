"""Cell content for the exploratory notebooks, one module per notebook.

Kept as plain Python rather than .ipynb JSON so the prose and the code are reviewable
in a diff. Each module exposes CELLS: a list of ("md" | "code", source) pairs.
"""

from __future__ import annotations

import importlib

NOTEBOOKS = {
    "01_dataset_exploration": "dataset_exploration",
    "02_curve_conditioning": "curve_conditioning",
    "03_model_diagnostics": "model_diagnostics",
    "04_prediction_demo": "prediction_demo",
    "05_inverse_design": "inverse_design",
}


def load_cells(module_name: str) -> list[tuple[str, str]]:
    """The CELLS list from one content module."""
    module = importlib.import_module(f"notebooks.content.{module_name}")
    return module.CELLS
