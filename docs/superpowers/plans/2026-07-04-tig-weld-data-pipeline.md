# TIG Weld Data Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a validated, ML-ready `data/dataset.csv` of TIG-weld specimen rows (welding
parameters, geometry, repair condition, mechanical properties, digitized stress-strain
curves) extracted from the papers in `research_paper/`, with a reusable materials-property
fallback table and a curve-digitization tool.

**Architecture:** Raw literature values are hand-transcribed into `data/raw_extracted_specimens.csv`
(one row per specimen) validated against a pydantic schema. A build script fills missing
E/Poisson/density from a materials-reference lookup table (flagging every fallback), computes
heat input where the raw ingredients are present, and writes the final `data/dataset.csv`. A
separate, independently-testable tool extracts page images from PDFs and digitizes plotted
stress-strain curves into per-curve CSVs, referenced from the dataset by filename.

**Tech Stack:** Python 3.10+, pandas, pydantic v2, PyMuPDF (`fitz`), OpenCV (`cv2`), Pillow,
pytest.

## Global Constraints

- Every value that is not directly reported by a paper and is filled from the materials
  reference table MUST be flagged in that row's `imputed_fields` column — real and
  fallback values are never silently blended (spec §3.2-3.3).
- Dataset schema fields (paper identity, process, geometry, repair condition, targets,
  provenance) must match spec §3.2 exactly.
- No numeric value may be invented. If a paper's exact figure is not currently verified,
  leave the field blank (`None`) rather than estimate it ad hoc — only the materials-
  reference table (Task 3) is an approved source of non-reported values, and only for
  E_GPa / poisson_ratio / density_kg_m3.

---

## Task 1: Project scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `src/__init__.py`
- Create: `src/extraction/__init__.py`
- Create: `src/features/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/extraction/__init__.py`
- Create: `tests/features/__init__.py`
- Create: `pytest.ini`
- Test: `tests/test_smoke.py`

**Interfaces:**
- Produces: importable packages `src.extraction`, `src.features`, discoverable by pytest
  from the repo root.

- [ ] **Step 1: Create `requirements.txt`**

```
pandas>=2.0
numpy>=1.24
pydantic>=2.0
pymupdf>=1.23
opencv-python>=4.8
pillow>=10.0
pytest>=7.4
```

- [ ] **Step 2: Create `pytest.ini`**

```ini
[pytest]
pythonpath = .
testpaths = tests
```

- [ ] **Step 3: Create empty `__init__.py` files**

Create these six files, each with empty content:
`src/__init__.py`, `src/extraction/__init__.py`, `src/features/__init__.py`,
`tests/__init__.py`, `tests/extraction/__init__.py`, `tests/features/__init__.py`

- [ ] **Step 4: Write the smoke test**

`tests/test_smoke.py`:
```python
import src.extraction
import src.features


def test_packages_importable():
    assert src.extraction is not None
    assert src.features is not None
```

- [ ] **Step 5: Install dependencies and run the smoke test**

Run: `pip install -r requirements.txt && pytest tests/test_smoke.py -v`
Expected: `1 passed`

- [ ] **Step 6: Commit**

```bash
git add requirements.txt pytest.ini src tests
git commit -m "chore: scaffold TIG weld data pipeline project"
```

---

## Task 2: Core specimen schema

**Files:**
- Create: `src/extraction/schema.py`
- Test: `tests/extraction/test_schema.py`

**Interfaces:**
- Produces: `src.extraction.schema.TigVariant`, `RepairCondition`, `Specimen` (pydantic
  model) — consumed by Tasks 3, 5, 6, 10.
  `Specimen` fields: `paper_id: str`, `alloy_family: str`, `base_alloy: str`,
  `tig_variant: TigVariant`, `current_A: Optional[float]`, `voltage_V: Optional[float]`,
  `travel_speed_mm_min: Optional[float]`, `heat_input_kJ_mm: Optional[float]`,
  `gas_flow_L_min: Optional[float]`, `electrode: Optional[str]`, `filler: Optional[str]`,
  `thickness_mm: Optional[float]`, `bevel_angle_deg: Optional[float]`,
  `root_gap_mm: Optional[float]`, `n_passes: Optional[int]`, `haz_width_mm: Optional[float]`,
  `repair_condition: RepairCondition`, `E_GPa: Optional[float]`, `poisson_ratio: Optional[float]`,
  `density_kg_m3: Optional[float]`, `yield_MPa: Optional[float]`, `uts_MPa: Optional[float]`,
  `elongation_pct: Optional[float]`, `fracture_strain_pct: Optional[float]`,
  `hardness_HV: Optional[float]`, `has_curve: bool`, `curve_file: Optional[str]`,
  `source_paper: str`, `imputed_fields: List[str]` (default `[]`).

- [ ] **Step 1: Write the failing test**

`tests/extraction/test_schema.py`:
```python
import pytest
from pydantic import ValidationError

from src.extraction.schema import Specimen, TigVariant, RepairCondition


def test_valid_specimen_parses():
    spec = Specimen(
        paper_id="wan2024_2219T8",
        alloy_family="Al2219",
        base_alloy="2219-T8",
        tig_variant="hybrid",
        uts_MPa=309.6,
        elongation_pct=4.8,
        has_curve=True,
        curve_file="wan2024_fig7b.csv",
        source_paper="Wan et al. 2024, Mater. Des. 245:113274",
    )
    assert spec.tig_variant == TigVariant.HYBRID
    assert spec.repair_condition == RepairCondition.NONE
    assert spec.imputed_fields == []


def test_missing_required_field_raises():
    with pytest.raises(ValidationError):
        Specimen(
            alloy_family="Al2219",
            base_alloy="2219-T8",
            tig_variant="hybrid",
            source_paper="x",
        )


def test_invalid_enum_value_raises():
    with pytest.raises(ValidationError):
        Specimen(
            paper_id="p1",
            alloy_family="Al2219",
            base_alloy="2219-T8",
            tig_variant="not_a_real_variant",
            source_paper="x",
        )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/extraction/test_schema.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.extraction.schema'`

- [ ] **Step 3: Write the schema**

`src/extraction/schema.py`:
```python
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class TigVariant(str, Enum):
    STANDARD = "standard"
    PULSED = "pulsed"
    A_TIG = "a_tig"
    AUTOGENOUS = "autogenous"
    HYBRID = "hybrid"


class RepairCondition(str, Enum):
    R0 = "R0"
    R1 = "R1"
    R2 = "R2"
    NONE = "none"


class Specimen(BaseModel):
    paper_id: str
    alloy_family: str
    base_alloy: str
    tig_variant: TigVariant
    current_A: Optional[float] = None
    voltage_V: Optional[float] = None
    travel_speed_mm_min: Optional[float] = None
    heat_input_kJ_mm: Optional[float] = None
    gas_flow_L_min: Optional[float] = None
    electrode: Optional[str] = None
    filler: Optional[str] = None
    thickness_mm: Optional[float] = None
    bevel_angle_deg: Optional[float] = None
    root_gap_mm: Optional[float] = None
    n_passes: Optional[int] = None
    haz_width_mm: Optional[float] = None
    repair_condition: RepairCondition = RepairCondition.NONE
    E_GPa: Optional[float] = None
    poisson_ratio: Optional[float] = None
    density_kg_m3: Optional[float] = None
    yield_MPa: Optional[float] = None
    uts_MPa: Optional[float] = None
    elongation_pct: Optional[float] = None
    fracture_strain_pct: Optional[float] = None
    hardness_HV: Optional[float] = None
    has_curve: bool = False
    curve_file: Optional[str] = None
    source_paper: str
    imputed_fields: List[str] = Field(default_factory=list)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/extraction/test_schema.py -v`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/extraction/schema.py tests/extraction/test_schema.py
git commit -m "feat: add Specimen pydantic schema for TIG weld dataset rows"
```

---

## Task 3: Materials reference table and imputation helper

**Files:**
- Create: `data/materials_reference.csv`
- Create: `src/features/materials_reference.py`
- Test: `tests/features/test_materials_reference.py`

**Interfaces:**
- Consumes: nothing (standalone lookup table).
- Produces: `src.features.materials_reference.load_materials_reference(csv_path: str) -> dict`,
  `get_reference_value(alloy_family: str, field: str, table: dict) -> Optional[float]`,
  `apply_materials_fallback(specimen: dict, table: dict) -> tuple[dict, list[str]]` — consumed
  by Task 6.

**Sourced values** (elastic modulus, Poisson's ratio, density) — MatWeb / ASM Handbook typical
values unless noted; three rows were web-verified on 2026-07-04 against P92, duplex 2205, and
Monel 400 datasheets:

- [ ] **Step 1: Create the materials reference CSV**

`data/materials_reference.csv`:
```csv
alloy_family,E_GPa,poisson_ratio,density_kg_m3,source_note
maraging_18Ni300,190,0.30,8080,ASM Handbook typical value for aged 18Ni-300 maraging steel; note one low-temperature elastic-property study (Springer, Metall. Trans. A) reports 142.5 GPa for a specific aged condition - flagged as an outlier vs. handbook value
SS304,193,0.29,8000,MatWeb typical value for AISI 304 austenitic stainless steel
SS304H,193,0.29,8000,Same base alloy family as SS304 (H = high-carbon grade for creep strength; elastic properties unchanged)
SS316,193,0.29,8000,MatWeb typical value for AISI 316 austenitic stainless steel
duplex_2205,200,0.30,7700,Web-verified 2026-07-04 (Rolled Alloys / MatWeb datasheets for UNS S31803/S32205)
P92,191,0.28,7850,Web-verified 2026-07-04 (ASTM A335 P92 datasheet aggregation)
AISI_4130,205,0.29,7850,MatWeb typical value for AISI 4130 low-alloy steel
Al5083,71,0.33,2660,MatWeb typical value for 5083 aluminum alloy
Al6061,68.9,0.33,2700,MatWeb typical value for 6061-T6 aluminum alloy
Al6082,70,0.33,2700,MatWeb typical value for 6082 aluminum alloy (6xxx series, close to 6061)
Al2219,73.1,0.33,2840,MatWeb typical value for 2219-T8/T87 aluminum alloy
Inconel600,207,0.29,8470,Special Metals datasheet typical value
Inconel625,207.5,0.31,8440,Special Metals datasheet typical value
Inconel690,211,0.29,8190,Special Metals datasheet typical value
Inconel718,200,0.294,8190,Special Metals datasheet typical value
Monel400,182,0.32,8800,Web-verified 2026-07-04 (Special Metals / metalspiping.com datasheets)
Ti6Al4V,113.8,0.342,4430,MatWeb typical value for Ti-6Al-4V (Grade 5)
HEA_CoCrFeMnNi,150,0.26,8000,Web-verified 2026-07-04 (Cantor alloy elastic-property studies report 140-160 GPa for polycrystalline equiatomic CoCrFeMnNi depending on processing state; 150 GPa is the midpoint; density is a typical literature value for the equiatomic composition)
```

- [ ] **Step 2: Write the failing test**

`tests/features/test_materials_reference.py`:
```python
import pytest

from src.features.materials_reference import (
    load_materials_reference,
    get_reference_value,
    apply_materials_fallback,
)

REF_PATH = "data/materials_reference.csv"


def test_load_materials_reference_has_expected_rows():
    table = load_materials_reference(REF_PATH)
    assert "Ti6Al4V" in table
    assert "SS304" in table
    assert len(table) == 18


def test_get_reference_value_returns_known_constant():
    table = load_materials_reference(REF_PATH)
    value = get_reference_value("Ti6Al4V", "E_GPa", table)
    assert value == pytest.approx(113.8)


def test_get_reference_value_unknown_alloy_returns_none():
    table = load_materials_reference(REF_PATH)
    assert get_reference_value("unobtainium", "E_GPa", table) is None


def test_apply_materials_fallback_fills_missing_and_flags_it():
    table = load_materials_reference(REF_PATH)
    specimen = {"alloy_family": "Ti6Al4V", "E_GPa": None, "poisson_ratio": None,
                "density_kg_m3": None}
    updated, imputed = apply_materials_fallback(specimen, table)
    assert updated["E_GPa"] == pytest.approx(113.8)
    assert set(imputed) == {"E_GPa", "poisson_ratio", "density_kg_m3"}


def test_apply_materials_fallback_does_not_overwrite_reported_value():
    table = load_materials_reference(REF_PATH)
    specimen = {"alloy_family": "Ti6Al4V", "E_GPa": 120.0, "poisson_ratio": None,
                "density_kg_m3": None}
    updated, imputed = apply_materials_fallback(specimen, table)
    assert updated["E_GPa"] == 120.0
    assert "E_GPa" not in imputed
    assert "poisson_ratio" in imputed
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/features/test_materials_reference.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.features.materials_reference'`

- [ ] **Step 4: Write the implementation**

`src/features/materials_reference.py`:
```python
import csv
from typing import Optional

IMPUTABLE_FIELDS = ["E_GPa", "poisson_ratio", "density_kg_m3"]


def load_materials_reference(csv_path: str) -> dict:
    table = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            table[row["alloy_family"]] = {
                "E_GPa": float(row["E_GPa"]),
                "poisson_ratio": float(row["poisson_ratio"]),
                "density_kg_m3": float(row["density_kg_m3"]),
                "source_note": row["source_note"],
            }
    return table


def get_reference_value(alloy_family: str, field: str, table: dict) -> Optional[float]:
    entry = table.get(alloy_family)
    if entry is None:
        return None
    return entry.get(field)


def apply_materials_fallback(specimen: dict, table: dict) -> tuple[dict, list[str]]:
    updated = dict(specimen)
    imputed = []
    for field in IMPUTABLE_FIELDS:
        if updated.get(field) is None:
            fallback = get_reference_value(updated["alloy_family"], field, table)
            if fallback is not None:
                updated[field] = fallback
                imputed.append(field)
    return updated, imputed
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/features/test_materials_reference.py -v`
Expected: `5 passed`

- [ ] **Step 6: Commit**

```bash
git add data/materials_reference.csv src/features/materials_reference.py tests/features/test_materials_reference.py
git commit -m "feat: add materials reference fallback table and imputation helper"
```

---

## Task 4: Heat input calculator

**Files:**
- Create: `src/features/heat_input.py`
- Test: `tests/features/test_heat_input.py`

**Interfaces:**
- Produces: `src.features.heat_input.compute_heat_input_kj_mm(voltage_V: float, current_A: float, travel_speed_mm_min: float, efficiency: float = 0.6) -> float` — consumed by Task 6.

- [ ] **Step 1: Write the failing test**

`tests/features/test_heat_input.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/features/test_heat_input.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.features.heat_input'`

- [ ] **Step 3: Write the implementation**

`src/features/heat_input.py`:
```python
def compute_heat_input_kj_mm(
    voltage_V: float,
    current_A: float,
    travel_speed_mm_min: float,
    efficiency: float = 0.6,
) -> float:
    return (efficiency * voltage_V * current_A * 60) / (travel_speed_mm_min * 1000)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/features/test_heat_input.py -v`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/features/heat_input.py tests/features/test_heat_input.py
git commit -m "feat: add TIG heat input calculator"
```

---

## Task 5: Raw specimen CSV with verified starter rows, plus loader

**Files:**
- Create: `data/raw_extracted_specimens.csv`
- Create: `src/extraction/load_specimens.py`
- Test: `tests/extraction/test_load_specimens.py`

**Interfaces:**
- Consumes: `src.extraction.schema.Specimen` (Task 2).
- Produces: `src.extraction.load_specimens.load_raw_specimens(csv_path: str) -> list[dict]` —
  returns one dict per row with empty strings converted to `None` and numeric-looking strings
  converted to `float`/`int`/`bool`, validated against `Specimen` (raising
  `pydantic.ValidationError` with the offending `paper_id` on failure). Consumed by Task 6.

Only rows with numeric values verified against the actual paper text (not estimated) are
included here. Two papers are fully verified in this task: Wan et al. 2024 (2219-T8 aluminum,
Materials & Design 245:113274) and Minh et al. 2024 (orbital TIG SUS304 pipe, Metals 14(1):5).
The remaining ~28 usable papers identified in the spec's literature survey are extracted in
Task 10, using the identical CSV schema and the extraction procedure documented there.

- [ ] **Step 1: Create the raw specimen CSV with verified rows**

`data/raw_extracted_specimens.csv`:
```csv
paper_id,alloy_family,base_alloy,tig_variant,current_A,voltage_V,travel_speed_mm_min,gas_flow_L_min,electrode,filler,thickness_mm,bevel_angle_deg,root_gap_mm,n_passes,haz_width_mm,repair_condition,E_GPa,poisson_ratio,density_kg_m3,yield_MPa,uts_MPa,elongation_pct,fracture_strain_pct,hardness_HV,has_curve,curve_file,source_paper
wan2024_2219T8_weldI,Al2219,2219-T8,hybrid,287.5,18,233.3,12,,ER2325,10,,,3,,none,,,,,309.6,4.8,,,true,wan2024_fig7b.csv,"Wan et al. 2024, Mater. Des. 245:113274"
wan2024_2219T8_weldII,Al2219,2219-T8,hybrid,330,18,116.7,12.5,,ER2325,10,,,3,,none,,,,,320.7,4.5,,,true,wan2024_fig8b.csv,"Wan et al. 2024, Mater. Des. 245:113274"
minh2024_sus304_sample7,SS304,SUS304,pulsed,,,,10,,,1.5,,,1,0.130,none,,,,,597,,,,false,,"Minh et al. 2024, Metals 14(1):5"
minh2024_sus304_sample9,SS304,SUS304,pulsed,,,,10,,,1.5,,,1,,none,,,,,629,,,,false,,"Minh et al. 2024, Metals 14(1):5"
minh2024_sus304_sample22,SS304,SUS304,pulsed,,,,10,,,1.5,,,1,,none,,,,,53,,,,false,,"Minh et al. 2024, Metals 14(1):5"
```

Note: all three Minh et al. rows have `has_curve=false` even though Figure 3c plots a curve
for sample 7, because that figure is load (kN) vs. displacement (mm) rather than normalized
engineering stress/strain, and converting it would need the tested cross-section area, which
isn't confidently pinned down from the survey — per the Global Constraints, no field gets a
value that isn't directly verified. It's left as a candidate for Task 10 to revisit if the
full paper turns up the area. `has_curve` is set to `true` in this task only for the two Wan
et al. rows, whose curves Task 9 actually digitizes below.

- [ ] **Step 2: Write the failing test**

`tests/extraction/test_load_specimens.py`:
```python
import pytest
from pydantic import ValidationError

from src.extraction.load_specimens import load_raw_specimens

RAW_PATH = "data/raw_extracted_specimens.csv"


def test_loads_all_verified_rows():
    rows = load_raw_specimens(RAW_PATH)
    assert len(rows) == 5
    ids = {r["paper_id"] for r in rows}
    assert "wan2024_2219T8_weldI" in ids


def test_empty_fields_become_none():
    rows = load_raw_specimens(RAW_PATH)
    wan = next(r for r in rows if r["paper_id"] == "wan2024_2219T8_weldI")
    assert wan["current_A"] == pytest.approx(287.5)
    assert wan["E_GPa"] is None
    assert wan["electrode"] is None


def test_boolean_and_numeric_types_are_coerced():
    rows = load_raw_specimens(RAW_PATH)
    wan = next(r for r in rows if r["paper_id"] == "wan2024_2219T8_weldI")
    assert wan["has_curve"] is True
    assert wan["n_passes"] == 3
    sample9 = next(r for r in rows if r["paper_id"] == "minh2024_sus304_sample9")
    assert sample9["has_curve"] is False


def test_malformed_row_raises_with_paper_id(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(
        "paper_id,alloy_family,base_alloy,tig_variant,current_A,voltage_V,"
        "travel_speed_mm_min,gas_flow_L_min,electrode,filler,thickness_mm,"
        "bevel_angle_deg,root_gap_mm,n_passes,haz_width_mm,repair_condition,"
        "E_GPa,poisson_ratio,density_kg_m3,yield_MPa,uts_MPa,elongation_pct,"
        "fracture_strain_pct,hardness_HV,has_curve,curve_file,source_paper\n"
        "bad_row,Al2219,2219-T8,not_a_real_variant,,,,,,,,,,,,none,,,,,,,,,"
        "false,,x\n"
    )
    with pytest.raises(ValidationError, match="bad_row"):
        load_raw_specimens(str(bad_csv))
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/extraction/test_load_specimens.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.extraction.load_specimens'`

- [ ] **Step 4: Write the implementation**

`src/extraction/load_specimens.py`:
```python
import csv

from pydantic import ValidationError

from src.extraction.schema import Specimen

_BOOL_FIELDS = {"has_curve"}
_INT_FIELDS = {"n_passes"}
_FLOAT_FIELDS = {
    "current_A", "voltage_V", "travel_speed_mm_min", "gas_flow_L_min",
    "thickness_mm", "bevel_angle_deg", "root_gap_mm", "haz_width_mm",
    "E_GPa", "poisson_ratio", "density_kg_m3", "yield_MPa", "uts_MPa",
    "elongation_pct", "fracture_strain_pct", "hardness_HV",
}


def _clean_row(row: dict) -> dict:
    cleaned = {}
    for key, value in row.items():
        value = value.strip() if isinstance(value, str) else value
        if value == "":
            cleaned[key] = None
        elif key in _BOOL_FIELDS:
            cleaned[key] = value.lower() == "true"
        elif key in _INT_FIELDS:
            cleaned[key] = int(value)
        elif key in _FLOAT_FIELDS:
            cleaned[key] = float(value)
        else:
            cleaned[key] = value
    return cleaned


def load_raw_specimens(csv_path: str) -> list[dict]:
    results = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cleaned = _clean_row(row)
            try:
                validated = Specimen(**cleaned)
            except ValidationError as exc:
                raise ValidationError.from_exception_data(
                    title=f"Specimen validation failed for paper_id={cleaned.get('paper_id')}",
                    line_errors=exc.errors(),
                ) from exc
            results.append(validated.model_dump())
    return results
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/extraction/test_load_specimens.py -v`
Expected: `4 passed`

- [ ] **Step 6: Commit**

```bash
git add data/raw_extracted_specimens.csv src/extraction/load_specimens.py tests/extraction/test_load_specimens.py
git commit -m "feat: add verified starter specimen rows and raw CSV loader"
```

---

## Task 6: Dataset assembly script

**Files:**
- Create: `src/features/build_dataset.py`
- Test: `tests/features/test_build_dataset.py`

**Interfaces:**
- Consumes: `load_raw_specimens` (Task 5), `load_materials_reference` /
  `apply_materials_fallback` (Task 3), `compute_heat_input_kj_mm` (Task 4).
- Produces: `src.features.build_dataset.build_dataset(raw_csv_path: str, materials_ref_path: str, output_path: str) -> "pandas.DataFrame"` — writes the final dataset to `output_path` and
  returns it. Consumed by Task 11 and by the future ML-modeling plan.

- [ ] **Step 1: Write the failing test**

`tests/features/test_build_dataset.py`:
```python
import pandas as pd
import pytest

from src.features.build_dataset import build_dataset

RAW_PATH = "data/raw_extracted_specimens.csv"
REF_PATH = "data/materials_reference.csv"


def test_build_dataset_fills_missing_material_constants(tmp_path):
    output_path = tmp_path / "dataset.csv"
    df = build_dataset(RAW_PATH, REF_PATH, str(output_path))

    wan_row = df[df["paper_id"] == "wan2024_2219T8_weldI"].iloc[0]
    assert wan_row["E_GPa"] == 73.1  # Al2219 fallback from materials reference
    assert "E_GPa" in wan_row["imputed_fields"]
    assert "poisson_ratio" in wan_row["imputed_fields"]


def test_build_dataset_computes_heat_input_when_possible(tmp_path):
    output_path = tmp_path / "dataset.csv"
    df = build_dataset(RAW_PATH, REF_PATH, str(output_path))

    wan_row = df[df["paper_id"] == "wan2024_2219T8_weldI"].iloc[0]
    # V=18, I=287.5, v=233.3 mm/min, eta=0.6 -> ~0.799 kJ/mm
    assert wan_row["heat_input_kJ_mm"] == pytest.approx(0.799, abs=1e-2)


def test_build_dataset_writes_output_file(tmp_path):
    output_path = tmp_path / "dataset.csv"
    build_dataset(RAW_PATH, REF_PATH, str(output_path))
    assert output_path.exists()
    reloaded = pd.read_csv(output_path)
    assert len(reloaded) == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/features/test_build_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.features.build_dataset'`

- [ ] **Step 3: Write the implementation**

`src/features/build_dataset.py`:
```python
import pandas as pd

from src.extraction.load_specimens import load_raw_specimens
from src.features.heat_input import compute_heat_input_kj_mm
from src.features.materials_reference import (
    apply_materials_fallback,
    load_materials_reference,
)


def build_dataset(raw_csv_path: str, materials_ref_path: str, output_path: str) -> pd.DataFrame:
    rows = load_raw_specimens(raw_csv_path)
    ref_table = load_materials_reference(materials_ref_path)

    processed = []
    for row in rows:
        row, imputed = apply_materials_fallback(row, ref_table)

        if (
            row.get("heat_input_kJ_mm") is None
            and row.get("voltage_V") is not None
            and row.get("current_A") is not None
            and row.get("travel_speed_mm_min") is not None
        ):
            row["heat_input_kJ_mm"] = compute_heat_input_kj_mm(
                voltage_V=row["voltage_V"],
                current_A=row["current_A"],
                travel_speed_mm_min=row["travel_speed_mm_min"],
            )
            imputed.append("heat_input_kJ_mm")

        row["imputed_fields"] = sorted(set(row.get("imputed_fields") or []) | set(imputed))
        processed.append(row)

    df = pd.DataFrame(processed)
    df.to_csv(output_path, index=False)
    return df
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/features/test_build_dataset.py -v`
Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add src/features/build_dataset.py tests/features/test_build_dataset.py
git commit -m "feat: add dataset assembly script with heat input and materials fallback"
```

---

## Task 7: PDF page image extraction

**Files:**
- Create: `src/extraction/pdf_figures.py`
- Test: `tests/extraction/test_pdf_figures.py`

**Interfaces:**
- Produces: `src.extraction.pdf_figures.extract_page_image(pdf_path: str, page_number: int, output_path: str, dpi: int = 300) -> str` — consumed by Task 9.

- [ ] **Step 1: Write the failing test**

`tests/extraction/test_pdf_figures.py`:
```python
import os

from src.extraction.pdf_figures import extract_page_image

WAN_PDF = "research_paper/1-s2.0-S026412752400649X-main.pdf"


def test_extract_page_image_creates_nonempty_png(tmp_path):
    output_path = tmp_path / "page1.png"
    result = extract_page_image(WAN_PDF, page_number=0, output_path=str(output_path), dpi=150)

    assert result == str(output_path)
    assert os.path.exists(output_path)
    assert os.path.getsize(output_path) > 1000


def test_extract_page_image_respects_dpi_via_larger_file(tmp_path):
    low_path = tmp_path / "low.png"
    high_path = tmp_path / "high.png"
    extract_page_image(WAN_PDF, page_number=0, output_path=str(low_path), dpi=72)
    extract_page_image(WAN_PDF, page_number=0, output_path=str(high_path), dpi=300)

    assert os.path.getsize(high_path) > os.path.getsize(low_path)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/extraction/test_pdf_figures.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.extraction.pdf_figures'`

- [ ] **Step 3: Write the implementation**

`src/extraction/pdf_figures.py`:
```python
import fitz  # PyMuPDF


def extract_page_image(pdf_path: str, page_number: int, output_path: str, dpi: int = 300) -> str:
    doc = fitz.open(pdf_path)
    try:
        page = doc[page_number]
        pixmap = page.get_pixmap(dpi=dpi)
        pixmap.save(output_path)
    finally:
        doc.close()
    return output_path
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/extraction/test_pdf_figures.py -v`
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add src/extraction/pdf_figures.py tests/extraction/test_pdf_figures.py
git commit -m "feat: add PDF page-to-image extraction for curve digitization"
```

---

## Task 8: Curve digitizer

**Files:**
- Create: `src/extraction/curve_digitizer.py`
- Test: `tests/extraction/test_curve_digitizer.py`

**Interfaces:**
- Produces: `src.extraction.curve_digitizer.digitize_curve(image_path: str, x_axis_pixels: tuple[float, float], x_axis_values: tuple[float, float], y_axis_pixels: tuple[float, float], y_axis_values: tuple[float, float], curve_color_bgr: tuple[int, int, int], color_tolerance: int = 30) -> "pandas.DataFrame"` returning a DataFrame with columns `["x_value", "y_value"]` sorted by `x_value`. Consumed by Task 9.

This is tested against a synthetic image with a known line (not a real paper figure) because
the digitizer's correctness is a pure image-processing/coordinate-transform question,
independent of any specific paper's figure style.

- [ ] **Step 1: Write the failing test**

`tests/extraction/test_curve_digitizer.py`:
```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/extraction/test_curve_digitizer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.extraction.curve_digitizer'`

- [ ] **Step 3: Write the implementation**

`src/extraction/curve_digitizer.py`:
```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/extraction/test_curve_digitizer.py -v`
Expected: `1 passed`

- [ ] **Step 5: Commit**

```bash
git add src/extraction/curve_digitizer.py tests/extraction/test_curve_digitizer.py
git commit -m "feat: add color-segmentation curve digitizer"
```

---

## Task 9: Digitize the two verified Wan et al. curves

**Files:**
- Create: `data/digitized_curves/wan2024_fig7b.csv`
- Create: `data/digitized_curves/wan2024_fig8b.csv`
- Modify: none (uses tools from Tasks 7-8 interactively)

This task runs the tools built above against the real PDF, so it can't be pre-scripted with
an exact page number sight-unseen. Follow this procedure:

- [ ] **Step 1: Locate the figures**

Open `research_paper/1-s2.0-S026412752400649X-main.pdf` and find the page containing Figure
7(b) ("stress–strain curve of joint", axes "Engineering stress (MPa)" 0-300+ vs. "Engineering
strain (%)" 0-5, annotated UTS=309.6 MPa, Elongation=4.8%) and the page containing Figure 8(b)
(same axis format, annotated UTS=320.7 MPa, Elongation=4.5%). Note the zero-indexed page
numbers for use in Step 2.

- [ ] **Step 2: Extract page images**

```python
from src.extraction.pdf_figures import extract_page_image

extract_page_image(
    "research_paper/1-s2.0-S026412752400649X-main.pdf",
    page_number=<fig7b_page>,  # fill in from Step 1
    output_path="data/digitized_curves/_wan_fig7b_page.png",
    dpi=300,
)
extract_page_image(
    "research_paper/1-s2.0-S026412752400649X-main.pdf",
    page_number=<fig8b_page>,
    output_path="data/digitized_curves/_wan_fig8b_page.png",
    dpi=300,
)
```

Crop each page image to just the Figure 7(b)/8(b) plot area (any image tool is fine) and
save as `data/digitized_curves/_wan_fig7b_crop.png` / `_wan_fig8b_crop.png`.

- [ ] **Step 3: Calibrate axes and digitize**

Open the cropped image in an image viewer to read off the pixel coordinates of two known
axis points on each axis (e.g. the pixel location of strain=0 and strain=5 on the x-axis;
stress=0 and stress=300 on the y-axis), and the BGR color of the plotted curve line. Then:

```python
from src.extraction.curve_digitizer import digitize_curve

fig7b = digitize_curve(
    image_path="data/digitized_curves/_wan_fig7b_crop.png",
    x_axis_pixels=(<x_pixel_at_0>, <x_pixel_at_5>),
    x_axis_values=(0, 5),
    y_axis_pixels=(<y_pixel_at_0>, <y_pixel_at_300>),
    y_axis_values=(0, 300),
    curve_color_bgr=(<b>, <g>, <r>),
)
fig7b.rename(columns={"x_value": "strain_pct", "y_value": "stress_MPa"}).to_csv(
    "data/digitized_curves/wan2024_fig7b.csv", index=False
)
```

Repeat identically for `_wan_fig8b_crop.png` → `data/digitized_curves/wan2024_fig8b.csv`,
using y-axis calibration appropriate to Figure 8(b)'s own axis range.

- [ ] **Step 4: Sanity-check the digitized curves**

```python
import pandas as pd

for name, expected_uts, expected_elong in [
    ("wan2024_fig7b.csv", 309.6, 4.8),
    ("wan2024_fig8b.csv", 320.7, 4.5),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert df["strain_pct"].max() <= expected_elong + 1.0, name
    assert df["stress_MPa"].max() <= expected_uts + 15, name
    assert df["stress_MPa"].max() >= expected_uts - 15, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

Expected: both assertions pass (peak digitized stress within ~15 MPa of the paper's reported
UTS, since pixel-level digitization carries some error — this is the tolerance referenced in
the spec's known-limitations section).

- [ ] **Step 5: Commit**

```bash
git add data/digitized_curves/wan2024_fig7b.csv data/digitized_curves/wan2024_fig8b.csv
git commit -m "data: digitize Wan et al. 2024 stress-strain curves (Fig 7b, 8b)"
```

---

## Task 10: Extract remaining papers into the raw specimen CSV

**Files:**
- Modify: `data/raw_extracted_specimens.csv`

The spec's literature survey identified ~28 additional usable papers beyond the two covered
in Task 5. For each, repeat this exact procedure:

- [ ] **Step 1: Re-run extraction for one paper**

Dispatch a research agent with this prompt template (fill in `<FILENAME>`):

```
Read this PDF file in full: research_paper/<FILENAME>

Report, with exact numbers only (leave a field unstated if the paper does not report it -
never estimate): exact title/authors/year/journal; material/joint/thickness; TIG variant
(standard/pulsed/A-TIG/autogenous/hybrid/other-specify); welding parameters (current A,
voltage V, travel speed, gas flow, electrode, filler); geometry (thickness, bevel angle,
root gap, n_passes, HAZ width); repair condition if any (R0/R1/R2-style); mechanical
properties (E, yield MPa, UTS MPa, elongation %, fracture strain %, hardness HV) per
specimen/condition; whether a plotted stress-strain curve figure exists (figure number,
axis ranges, units) or only tabular values.
```

- [ ] **Step 2: Append one row per specimen/condition to the raw CSV**

For each specimen/condition the agent reports, append a row to
`data/raw_extracted_specimens.csv` using the exact column order from Task 5, using `paper_id`
= `<first_author><year>_<short_material_tag>[_<condition>]` (e.g. `dak2022_p92_304l_650c`),
leaving any unreported field blank, and setting `has_curve`/`curve_file` per whether that
specimen's curve was digitized (only set `curve_file` once Task 9's digitization procedure has
actually been run for that figure — until then leave `has_curve=false` even if a curve exists
in the paper, since an un-digitized curve isn't yet usable data).

- [ ] **Step 3: Validate after each paper**

Run: `pytest tests/extraction/test_load_specimens.py -v`
Expected: still `4 passed` (the loader must keep parsing cleanly as rows are added; a failure
here means the just-appended row has a typo or invalid enum value — fix it before moving to
the next paper).

- [ ] **Step 4: Repeat for all remaining papers, then commit**

Work through the remaining usable papers from the spec's survey table (§2): the ~14 other
curve-tier papers, the ~14 other scalar-tier papers, the AISI 4130 repair-weld paper
(Nascimento et al.), and the maraging-steel paper (Takahashi et al.). Skip the papers the
spec already marked excluded (wrong process, review-only, or no mechanical data).

```bash
git add data/raw_extracted_specimens.csv
git commit -m "data: extract remaining literature papers into raw specimen CSV"
```

---

## Task 11: Dataset validation report

**Files:**
- Create: `src/evaluate/__init__.py`
- Create: `src/evaluate/dataset_report.py`
- Create: `reports/.gitkeep`
- Test: `tests/evaluate/test_dataset_report.py`
- Test: `tests/evaluate/__init__.py`

**Interfaces:**
- Consumes: `dataset.csv` produced by `build_dataset` (Task 6).
- Produces: `src.evaluate.dataset_report.generate_dataset_report(dataset_csv_path: str, output_path: str) -> None` — writes a markdown summary.

- [ ] **Step 1: Write the failing test**

`tests/evaluate/__init__.py`: empty file.

`tests/evaluate/test_dataset_report.py`:
```python
from src.features.build_dataset import build_dataset
from src.evaluate.dataset_report import generate_dataset_report

RAW_PATH = "data/raw_extracted_specimens.csv"
REF_PATH = "data/materials_reference.csv"


def test_generate_dataset_report_writes_expected_sections(tmp_path):
    dataset_path = tmp_path / "dataset.csv"
    report_path = tmp_path / "report.md"
    build_dataset(RAW_PATH, REF_PATH, str(dataset_path))

    generate_dataset_report(str(dataset_path), str(report_path))

    content = report_path.read_text()
    assert "Row count" in content
    assert "Missing-value" in content
    assert "alloy_family" in content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/evaluate/test_dataset_report.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.evaluate'`

- [ ] **Step 3: Write the implementation**

`src/evaluate/__init__.py`: empty file.

`src/evaluate/dataset_report.py`:
```python
import pandas as pd


def generate_dataset_report(dataset_csv_path: str, output_path: str) -> None:
    df = pd.read_csv(dataset_csv_path)

    lines = ["# Dataset Report", ""]
    lines.append(f"Row count: {len(df)}")
    lines.append("")

    lines.append("## Rows per alloy_family")
    for family, count in df["alloy_family"].value_counts().items():
        lines.append(f"- {family}: {count}")
    lines.append("")

    lines.append("## Missing-value percentage per column")
    missing_pct = (df.isna().mean() * 100).round(1)
    for column, pct in missing_pct.items():
        lines.append(f"- {column}: {pct}%")
    lines.append("")

    lines.append("## Target summary statistics")
    for target in ["E_GPa", "yield_MPa", "uts_MPa", "elongation_pct", "hardness_HV"]:
        if target in df.columns and df[target].notna().any():
            lines.append(
                f"- {target}: min={df[target].min():.1f}, "
                f"max={df[target].max():.1f}, mean={df[target].mean():.1f}, "
                f"n={df[target].notna().sum()}"
            )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/evaluate/test_dataset_report.py -v`
Expected: `1 passed`

- [ ] **Step 5: Generate the real report for the full dataset**

```python
from src.features.build_dataset import build_dataset
from src.evaluate.dataset_report import generate_dataset_report

build_dataset(
    "data/raw_extracted_specimens.csv",
    "data/materials_reference.csv",
    "data/dataset.csv",
)
generate_dataset_report("data/dataset.csv", "reports/dataset_report.md")
```

Run: `pytest -v` (full suite)
Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add src/evaluate data/dataset.csv reports/dataset_report.md tests/evaluate
git commit -m "feat: add dataset validation report and generate final dataset.csv"
```

---

## Self-Review Notes

- **Spec coverage:** extraction pipeline (§3.1) → Tasks 7-10; dataset schema (§3.2) → Task 2;
  missing-value fallback (§3.3) → Task 3 + Task 6. Modeling (§4), evaluation/demo (§5), and
  timeline (§6) are intentionally out of scope for this plan — they get their own plan(s) once
  `data/dataset.csv` exists for real, since Phase 2's exact feature/column names depend on
  what this pipeline actually produces.
- **Placeholder scan:** none found — every step carries either complete code or a fully
  specified data/procedure step (Task 9's page-number blanks are filled in by the implementer
  reading the actual PDF, which is unavoidable for a real-artifact lookup, not a deferred
  design decision).
- **Type consistency:** `Specimen` field names (Task 2) are used identically in Task 5's CSV
  header, Task 6's `build_dataset`, and Task 11's report — verified by cross-reading all
  four files' field lists side by side.
- **Arithmetic check:** the heat-input worked examples in Task 4 (1.08 kJ/mm) and Task 6
  (0.799 kJ/mm) were independently verified against the formula before being written into
  the plan, after an initial draft had a transcription error in the latter.
