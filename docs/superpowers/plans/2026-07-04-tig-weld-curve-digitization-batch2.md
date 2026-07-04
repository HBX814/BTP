# TIG Weld Curve Digitization Batch 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Digitize the ~41 plotted stress-strain curves across 12 papers in `research_paper/`
that the original data-pipeline plan's Task 10 identified but deliberately left un-digitized
(`has_curve=false`), using the curve-digitization tool already built and approved in that
plan's Tasks 7-8, then regenerate the final `data/dataset.csv`.

**Architecture:** Identical to the original plan's Task 9 (already executed for 2 curves):
for each figure, extract the PDF page as a high-DPI image, crop to the plot area, calibrate
two axis points per axis by opening the cropped image, then run `digitize_curve` with the
calibration + curve color to produce a `(strain_pct, stress_MPa)` (or `(strain, stress_MPa)`
for the two true-stress-strain papers) CSV. No new tooling is introduced — this plan only
applies the existing tool to more figures and updates the two files it touches downstream.

**Tech Stack:** Same as the base plan: Python 3.10+, PyMuPDF (`fitz`), OpenCV (`cv2`), Pillow,
pandas, pytest. Uses `src.extraction.pdf_figures.extract_page_image` and
`src.extraction.curve_digitizer.digitize_curve` (both already implemented, tested, and
committed on `master`).

## Global Constraints

- No numeric value may be invented. Sanity-check every digitized curve against the paper's
  own reported scalar values (already present in `data/raw_extracted_specimens.csv` for every
  row this plan attaches a curve to) with the same tolerance band used in the base plan's
  Task 9 (peak stress within ~15 MPa of reported UTS where UTS is reported; peak strain within
  ~1.0 percentage point of reported elongation where elongation is reported). If a paper doesn't
  report UTS/elongation for a row (e.g. some Dak2025b/Yelamasetti rows lack elongation), skip
  that half of the check and say so in the task's self-review — do not invent a target to check
  against.
- Two papers' curves (Pan et al. 2022, Pan et al. 2023) are **true** stress-strain, not
  engineering stress-strain. Name their output columns `true_strain,true_stress_MPa` (not
  `strain_pct,stress_MPa`) so a downstream consumer can't mistake one for the other, and do not
  attempt to convert between true and engineering — the papers don't give the data needed to
  do that convincingly. For these two papers only, the sanity check in Tasks 8 and 12 is a
  lower-bound-plus-margin check against the recorded engineering `uts_MPa` (true stress >=
  engineering stress at the same point), not a tight match — neither paper independently states
  a "peak true stress" figure to match against, so treating the recorded UTS as an exact target
  would itself be inventing precision the source doesn't have.
- `has_curve`/`curve_file` in `data/raw_extracted_specimens.csv` must only flip to
  `true`/`<filename>` for a row once that row's curve is actually digitized and committed —
  never mark it before the CSV exists (same rule the base plan's Task 10 already followed).
- All intermediate/throwaway PNGs (page renders, crops, cleaned crops, verification plots) must
  be deleted after use and must not be committed — only the final per-curve CSV goes in.
- Every task's `data/raw_extracted_specimens.csv` edit is the only CSV write for that task;
  `data/dataset.csv` is regenerated once, in the final task, not per-paper.

---

## Task 1: Digitize Dak & Pandey 2022 curves (P92/304L, Fig 23c)

**Files:**
- Create: `data/digitized_curves/dak2022_fig23c_vgroove_aw.csv`
- Create: `data/digitized_curves/dak2022_fig23c_vgroove_pwht.csv`
- Create: `data/digitized_curves/dak2022_fig23c_narrowgroove_aw.csv`
- Create: `data/digitized_curves/dak2022_fig23c_narrowgroove_pwht.csv`
- Modify: `data/raw_extracted_specimens.csv` (4 rows)

**Interfaces:**
- Consumes: `src.extraction.pdf_figures.extract_page_image(pdf_path, page_number, output_path, dpi=300) -> str`, `src.extraction.curve_digitizer.digitize_curve(image_path, x_axis_pixels, x_axis_values, y_axis_pixels, y_axis_values, curve_color_bgr, color_tolerance=30) -> pandas.DataFrame` (returns columns `["x_value", "y_value"]`).

PDF: `research_paper/1-s2.0-S1526612522004315-main.pdf`. Figure: **23(c)** — "Stress-strain
curve for various specimens", a single plot with 6 overlaid engineering stress-strain curves
(axes: Engineering strain 0-90%, Engineering stress 0-800-900 MPa). Only 4 of the 6 curves are
usable here — the P92 base-metal and 304L SS base-metal curves are unwelded reference curves
and are correctly absent from `data/raw_extracted_specimens.csv` (Task 10 excluded bare
base-metal rows); do not digitize them.

The 4 usable curves map to these rows (already in `data/raw_extracted_specimens.csv`, currently
`has_curve=false,curve_file=`) by their reported UTS/elongation (use these to tell the curves
apart once digitized, since the legend labels the 6 curves as "P92 BM / 304L BM / As-weld
(V-groove) / PWHT (V-groove) / As-weld (Narrow V-groove) / PWHT (Narrow V-groove)"):

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `dak2022_p92_304l_vgroove_aw` | `dak2022_fig23c_vgroove_aw.csv` | 660 | 35.89 |
| `dak2022_p92_304l_vgroove_pwht` | `dak2022_fig23c_vgroove_pwht.csv` | 643 | 36.96 |
| `dak2022_p92_304l_narrowgroove_aw` | `dak2022_fig23c_narrowgroove_aw.csv` | 640 | 43.08 |
| `dak2022_p92_304l_narrowgroove_pwht` | `dak2022_fig23c_narrowgroove_pwht.csv` | 609 | 32.80 |

- [ ] **Step 1: Locate the figure**

Open `research_paper/1-s2.0-S1526612522004315-main.pdf` and find the page containing Figure
23, panel (c). Note the zero-indexed page number.

- [ ] **Step 2: Extract the page image and crop**

```python
from src.extraction.pdf_figures import extract_page_image

extract_page_image(
    "research_paper/1-s2.0-S1526612522004315-main.pdf",
    page_number=<fig23c_page>,
    output_path="data/digitized_curves/_dak2022_fig23c_page.png",
    dpi=300,
)
```

Crop to just the Figure 23(c) plot area (any image tool is fine) and save as
`data/digitized_curves/_dak2022_fig23c_crop.png`. If a legend box sits inside the plot area and
shares a color with one of the 6 curves, paint over just the legend box in white first (per the
approach documented in the base plan's Task 9 report,
`.superpowers/sdd/task-9-report.md`) so it doesn't inject spurious same-colored pixels.

- [ ] **Step 3: Calibrate axes and digitize each of the 4 curves**

Open the cropped image, read off the pixel coordinates of two known points on each axis
(strain=0 and strain=90 on the x-axis; stress=0 and stress=900 on the y-axis, or whatever the
plot's actual printed tick values are — read them from the image, don't assume), and the BGR
color of each of the 4 usable curves (skip the P92 BM and 304L BM curve colors). Then, for each
of the 4 rows in the table above:

```python
from src.extraction.curve_digitizer import digitize_curve

df = digitize_curve(
    image_path="data/digitized_curves/_dak2022_fig23c_crop.png",
    x_axis_pixels=(<x_pixel_at_0>, <x_pixel_at_max>),
    x_axis_values=(0, <max_strain_pct_on_axis>),
    y_axis_pixels=(<y_pixel_at_0>, <y_pixel_at_max>),
    y_axis_values=(0, <max_stress_MPa_on_axis>),
    curve_color_bgr=(<b>, <g>, <r>),
)
df.rename(columns={"x_value": "strain_pct", "y_value": "stress_MPa"}).to_csv(
    "data/digitized_curves/<curve_file for this row>", index=False
)
```

- [ ] **Step 4: Sanity-check each curve**

```python
import pandas as pd

checks = [
    ("dak2022_fig23c_vgroove_aw.csv", 660, 35.89),
    ("dak2022_fig23c_vgroove_pwht.csv", 643, 36.96),
    ("dak2022_fig23c_narrowgroove_aw.csv", 640, 43.08),
    ("dak2022_fig23c_narrowgroove_pwht.csv", 609, 32.80),
]
for name, expected_uts, expected_elong in checks:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    assert abs(df["strain_pct"].max() - expected_elong) <= 1.0, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

Expected: all 4 assertions pass. If one of the 4 curves is clearly out of tolerance, you likely
matched the wrong curve to the wrong row (re-check which legend entry has which color) — do not
loosen the tolerance to make it pass.

- [ ] **Step 5: Update the raw specimen CSV**

Open `data/raw_extracted_specimens.csv` and, for each of the 4 `paper_id`s in the table above,
set `has_curve` to `true` and `curve_file` to the corresponding filename from the table.

- [ ] **Step 6: Delete intermediate files and commit**

Delete `_dak2022_fig23c_page.png` and `_dak2022_fig23c_crop.png` (and any other scratch PNGs
created along the way) — they must not be committed.

```bash
git add data/digitized_curves/dak2022_fig23c_*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Dak & Pandey 2022 P92/304L stress-strain curves (Fig 23c)"
```

---

## Task 2: Digitize Ji et al. 2023 curves (6061-T6 T-joint, Fig 11b/c)

**Files:**
- Create: `data/digitized_curves/ji2023_fig11b.csv`
- Create: `data/digitized_curves/ji2023_fig11c.csv`
- Modify: `data/raw_extracted_specimens.csv` (2 rows)

PDF: `research_paper/1-s2.0-S223878542302817X-main.pdf`. This is a large file (>20MB) — if a
direct page-image render is slow or a direct `Read` of the PDF fails, use `pdftotext -layout`
for text and render only the specific page(s) you need as images via
`extract_page_image`, per the approach already used successfully for this same PDF during the
base plan's Task 10 (see `.superpowers/sdd/progress.md`, Task 10 notes, if you want the prior
agent's exact workaround).

Two curves, each on its own figure panel:
- **Figure 11(b)** — full-welding joint. Axes: Tensile stress (MPa) 0-140 (approx.), Engineering
  Strain (%) 0-10.
- **Figure 11(c)** — single-pass welding joint. Axes: Tensile stress (MPa) 0-100 (approx.),
  Engineering Strain (%) 0-4.

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `ji2023_6061t6_fullweld` | `ji2023_fig11b.csv` | 115 | 6.44 |
| `ji2023_6061t6_singlepass` | `ji2023_fig11c.csv` | 77.32 | 3.66 |

- [ ] **Step 1: Locate the figures**

Find the page containing Figure 11 (panels a/b/c — panel (a) is the base-metal curve, not
needed). Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize both curves**

Follow the same procedure as Task 1 Steps 2-3: `extract_page_image` → crop each panel
separately (or crop once and digitize both from the same crop if they're in the same panel
region — check the actual figure layout) → calibrate axes for each panel individually (their
axis ranges differ) → `digitize_curve` → rename columns to `strain_pct,stress_MPa` → save to
the `curve_file` from the table above.

- [ ] **Step 3: Sanity-check**

```python
import pandas as pd

for name, expected_uts, expected_elong in [
    ("ji2023_fig11b.csv", 115, 6.44),
    ("ji2023_fig11c.csv", 77.32, 3.66),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    assert abs(df["strain_pct"].max() - expected_elong) <= 1.0, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for `ji2023_6061t6_fullweld` and
`ji2023_6061t6_singlepass` per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/ji2023_fig11*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Ji et al. 2023 6061-T6 T-joint stress-strain curves (Fig 11b/c)"
```

---

## Task 3: Digitize Vinoth Kumar & Balasubramanian 2018 curves (Super304HCu, Fig 2)

**Files:**
- Create: `data/digitized_curves/vinothkumar2018_fig2_rt.csv`
- Create: `data/digitized_curves/vinothkumar2018_fig2_550c.csv`
- Create: `data/digitized_curves/vinothkumar2018_fig2_600c.csv`
- Create: `data/digitized_curves/vinothkumar2018_fig2_650c.csv`
- Modify: `data/raw_extracted_specimens.csv` (4 rows)

PDF: `research_paper/1-s2.0-S2352340918301975-main.pdf`. Figure 2 — "Engineering stress-strain
curves of autogenous GTAW weld joint of Super 304H at different test temperature": 4 curves
labeled AUTO PC RT / 550°C / 600°C / 650°C. Axes: Engineering Stress (MPa) 0-600; Engineering
Strain **as a fraction, not percent** (axis range 0.0-0.6) — multiply by 100 before saving so
the output is consistent with every other curve file in `data/digitized_curves/` (all of which
use `strain_pct`).

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `vinothkumar2018_304hcu_rt` | `vinothkumar2018_fig2_rt.csv` | 570 | 39.2 |
| `vinothkumar2018_304hcu_550c` | `vinothkumar2018_fig2_550c.csv` | 444 | 38.6 |
| `vinothkumar2018_304hcu_600c` | `vinothkumar2018_fig2_600c.csv` | 425 | 35.1 |
| `vinothkumar2018_304hcu_650c` | `vinothkumar2018_fig2_650c.csv` | 395 | 39.4 |

- [ ] **Step 1: Locate the figure**

Find the page containing Figure 2. Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize all 4 curves**

Follow Task 1's Steps 2-3 procedure. Calibrate the y-axis in MPa as printed. Calibrate the
x-axis using the printed fractional values (e.g. pixel-at-0.0 and pixel-at-0.6), then convert:
after calling `digitize_curve` with `x_axis_values=(0, 0.6)` (or whatever the actual printed
max is), multiply the resulting `x_value` column by 100 before renaming/saving:

```python
df = digitize_curve(..., x_axis_values=(0, <max_fraction_on_axis>), ...)
df["x_value"] = df["x_value"] * 100
df.rename(columns={"x_value": "strain_pct", "y_value": "stress_MPa"}).to_csv(..., index=False)
```

- [ ] **Step 3: Sanity-check**

```python
import pandas as pd

for name, expected_uts, expected_elong in [
    ("vinothkumar2018_fig2_rt.csv", 570, 39.2),
    ("vinothkumar2018_fig2_550c.csv", 444, 38.6),
    ("vinothkumar2018_fig2_600c.csv", 425, 35.1),
    ("vinothkumar2018_fig2_650c.csv", 395, 39.4),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    assert abs(df["strain_pct"].max() - expected_elong) <= 1.0, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 4 `vinothkumar2018_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/vinothkumar2018_fig2_*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Vinoth Kumar & Balasubramanian 2018 Super304HCu curves (Fig 2)"
```

---

## Task 4: Digitize Mani et al. 2021 curves (Monel400/SS316L, Fig 6)

**Files:**
- Create: `data/digitized_curves/mani2021_fig6_ut.csv`
- Create: `data/digitized_curves/mani2021_fig6_ht.csv`
- Create: `data/digitized_curves/mani2021_fig6_ct.csv`
- Modify: `data/raw_extracted_specimens.csv` (3 rows)

PDF: `research_paper/Digital_Image_Correlation_of_Tensile_Properties_fo.pdf`. Figure 6 —
"Engineering stress strain graph for HT, CT, and UT specimens": 3 curves (blue=UT, red=HT,
yellow/orange=CT). Axes: Tensile Stress (MPa) 0-700; % Tensile Strain 0-40.

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `mani2021_monel400_ss316l_ut` | `mani2021_fig6_ut.csv` | 548.06 | 24.81 |
| `mani2021_monel400_ss316l_ht` | `mani2021_fig6_ht.csv` | 574.26 | 29.65 |
| `mani2021_monel400_ss316l_ct` | `mani2021_fig6_ct.csv` | 659.11 | 34.37 |

- [ ] **Step 1: Locate the figure**

Find the page containing Figure 6. Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize all 3 curves**

Follow Task 1's Steps 2-3 procedure (axes already in MPa and %, no unit conversion needed).

- [ ] **Step 3: Sanity-check**

```python
import pandas as pd

for name, expected_uts, expected_elong in [
    ("mani2021_fig6_ut.csv", 548.06, 24.81),
    ("mani2021_fig6_ht.csv", 574.26, 29.65),
    ("mani2021_fig6_ct.csv", 659.11, 34.37),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    assert abs(df["strain_pct"].max() - expected_elong) <= 1.0, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 3 `mani2021_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/mani2021_fig6_*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Mani et al. 2021 Monel400/SS316L stress-strain curves (Fig 6)"
```

---

## Task 5: Digitize Yelamasetti et al. 2024 curves (SDSS/SS316L, Fig 7a/b)

**Files:**
- Create: `data/digitized_curves/yelamasetti2024_fig7a_cc_rt.csv`
- Create: `data/digitized_curves/yelamasetti2024_fig7a_pc_rt.csv`
- Create: `data/digitized_curves/yelamasetti2024_fig7b_pc_ht.csv`
- Create: `data/digitized_curves/yelamasetti2024_fig7b_cc_ht.csv`
- Modify: `data/raw_extracted_specimens.csv` (4 rows)

PDF: `research_paper/Mechanical_and_micro-structural_studies_of_pulsed_.pdf`. Two panels:
- **Figure 7(a)** — room temperature (27°C): 2 curves, CC-TIG(RT) and PC-TIG(RT). Axes:
  Tensile Stress (MPa) 0-800; Strain rate (%, actually strain) 0-60.
- **Figure 7(b)** — elevated temperature (350°C): 2 curves, PC-TIG(HT) and CC-TIG(HT). Axes:
  Tensile Stress (MPa) 0-500; Strain (%) 0-12.

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `yelamasetti2024_sdss_ss316l_cc_rt` | `yelamasetti2024_fig7a_cc_rt.csv` | 600 | 26 |
| `yelamasetti2024_sdss_ss316l_pc_rt` | `yelamasetti2024_fig7a_pc_rt.csv` | 695 | 29 |
| `yelamasetti2024_sdss_ss316l_pc_ht` | `yelamasetti2024_fig7b_pc_ht.csv` | 475 | 21 |
| `yelamasetti2024_sdss_ss316l_cc_ht` | `yelamasetti2024_fig7b_cc_ht.csv` | 456 | 20 |

- [ ] **Step 1: Locate the figure**

Find the page containing Figure 7 (panels a and b). Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize all 4 curves**

Follow Task 1's Steps 2-3 procedure. Panel (a) and panel (b) have different y-axis ranges (0-800
vs 0-500) and different x-axis ranges (0-60% vs 0-12%) — calibrate each panel separately.

- [ ] **Step 3: Sanity-check**

```python
import pandas as pd

for name, expected_uts, expected_elong in [
    ("yelamasetti2024_fig7a_cc_rt.csv", 600, 26),
    ("yelamasetti2024_fig7a_pc_rt.csv", 695, 29),
    ("yelamasetti2024_fig7b_pc_ht.csv", 475, 21),
    ("yelamasetti2024_fig7b_cc_ht.csv", 456, 20),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    assert abs(df["strain_pct"].max() - expected_elong) <= 1.0, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 4 `yelamasetti2024_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/yelamasetti2024_fig7*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Yelamasetti et al. 2024 SDSS/SS316L stress-strain curves (Fig 7a/b)"
```

---

## Task 6: Digitize Dewangan et al. 2024 curves (Ti-6Al-4V, Fig 10)

**Files:**
- Create: `data/digitized_curves/dewangan2024_fig10_platea.csv`
- Create: `data/digitized_curves/dewangan2024_fig10_plateb.csv`
- Modify: `data/raw_extracted_specimens.csv` (2 rows)

PDF: `research_paper/Microstructural_Changes_Tensile_and_Hardness_Behav.pdf`. Figure 10 —
combined plot, curves for Plate-A and Plate-B. Axes: Tensile strain (mm/mm, i.e. a fraction)
0-0.16; Tensile stress (MPa) 0-450. Convert the strain fraction to percent (×100) before saving,
same as Task 3.

Note: `elongation_pct` is blank for both rows in `data/raw_extracted_specimens.csv` (the paper
only reports elongation in absolute mm, not %, with no gauge length given — Task 10 correctly
left it blank rather than guess). So the elongation half of the sanity check has no target to
compare against — only check UTS, and say so in your self-review per the Global Constraints.

| paper_id | curve_file | expected UTS (MPa) |
|---|---|---|
| `dewangan2024_ti6al4v_platea` | `dewangan2024_fig10_platea.csv` | 420 |
| `dewangan2024_ti6al4v_plateb` | `dewangan2024_fig10_plateb.csv` | 430 |

- [ ] **Step 1: Locate the figure**

Find the page containing Figure 10. Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize both curves**

Follow Task 1's Steps 2-3 procedure, with the fraction-to-percent conversion from Task 3 Step 2
applied to the x-axis.

- [ ] **Step 3: Sanity-check (UTS only — no elongation target exists for this paper)**

```python
import pandas as pd

for name, expected_uts in [
    ("dewangan2024_fig10_platea.csv", 420),
    ("dewangan2024_fig10_plateb.csv", 430),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 2 `dewangan2024_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/dewangan2024_fig10_*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Dewangan et al. 2024 Ti-6Al-4V stress-strain curves (Fig 10)"
```

---

## Task 7: Digitize Alzahrani et al. 2025 curves (EN AW-6082, Fig 11a/c/e)

**Files:**
- Create: `data/digitized_curves/alzahrani2025_fig11a.csv`
- Create: `data/digitized_curves/alzahrani2025_fig11c.csv`
- Create: `data/digitized_curves/alzahrani2025_fig11e.csv`
- Modify: `data/raw_extracted_specimens.csv` (3 rows)

PDF: `research_paper/jmmp-09-00021.pdf`. Three separate panels (not overlaid — one curve per
panel):
- **Figure 11(a)** — ER5356 filler. Axes: Stress 0-300 MPa, Strain 0-12%.
- **Figure 11(c)** — ER4043 filler. Axes: Stress 0-250 MPa, Strain 0-8%.
- **Figure 11(e)** — ER4047 filler. Axes: Stress 0-~220 MPa (gridlines to 200), Strain 0-6%.

(Panels b/d/f are the same data in ln-ln form for strain-hardening-exponent fitting — not
needed here.)

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `alzahrani2025_6082_er5356` | `alzahrani2025_fig11a.csv` | 278 | 10.5 |
| `alzahrani2025_6082_er4043` | `alzahrani2025_fig11c.csv` | 239 | 7.5 |
| `alzahrani2025_6082_er4047` | `alzahrani2025_fig11e.csv` | 204 | 5.2 |

- [ ] **Step 1: Locate the figures**

Find the page containing Figure 11 (panels a-f). Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize all 3 curves**

Follow Task 1's Steps 2-3 procedure, cropping each panel separately since each has its own axis
range.

- [ ] **Step 3: Sanity-check**

```python
import pandas as pd

for name, expected_uts, expected_elong in [
    ("alzahrani2025_fig11a.csv", 278, 10.5),
    ("alzahrani2025_fig11c.csv", 239, 7.5),
    ("alzahrani2025_fig11e.csv", 204, 5.2),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    assert abs(df["strain_pct"].max() - expected_elong) <= 1.0, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 3 `alzahrani2025_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/alzahrani2025_fig11*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Alzahrani et al. 2025 EN AW-6082 stress-strain curves (Fig 11a/c/e)"
```

---

## Task 8: Digitize Pan et al. 2023 curves (6061-T6 T-joint, true stress-strain, Fig 8a)

**Files:**
- Create: `data/digitized_curves/pan2023b_fig8a_100a.csv`
- Create: `data/digitized_curves/pan2023b_fig8a_140a.csv`
- Create: `data/digitized_curves/pan2023b_fig8a_170a.csv`
- Create: `data/digitized_curves/pan2023b_fig8a_220a.csv`
- Modify: `data/raw_extracted_specimens.csv` (4 rows)

PDF: `research_paper/materials-16-04864-v3.pdf`. Figure 8(a) — **true** stress-true strain
(all 4 currents overlaid). Axes: true strain 0.00-0.20, true stress 0-240 MPa.

Per this plan's Global Constraints, this is true stress-strain data — save with columns
`true_strain,true_stress_MPa`, not `strain_pct,stress_MPa`:

```python
df = digitize_curve(...)
df.rename(columns={"x_value": "true_strain", "y_value": "true_stress_MPa"}).to_csv(
    "data/digitized_curves/<curve_file>", index=False
)
```

`data/raw_extracted_specimens.csv` records `uts_MPa` (engineering UTS) for these rows. True
stress at a given point is always >= engineering stress at that same point (true = engineering
x (1 + engineering strain)), so the recorded `uts_MPa` is a **lower bound**, not a target to
match — neither this plan's brainstorm nor the paper itself states an independent "peak true
stress" number. Check that the digitized peak is at or above `uts_MPa`, and within a further
20 MPa above it (a generous margin for a low-ductility weld specimen, where elongation is
small enough that the true/engineering gap stays modest) — not a tight match to it.

| paper_id | curve_file | recorded uts_MPa (lower bound, not a target) |
|---|---|---|
| `pan2023b_6061_100a` | `pan2023b_fig8a_100a.csv` | 239.2 |
| `pan2023b_6061_140a` | `pan2023b_fig8a_140a.csv` | 242.3 |
| `pan2023b_6061_170a` | `pan2023b_fig8a_170a.csv` | 233.8 |
| `pan2023b_6061_220a` | `pan2023b_fig8a_220a.csv` | 235.5 |

- [ ] **Step 1: Locate the figure**

Find the page containing Figure 8(a). Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize all 4 curves**

Follow Task 1's Steps 2-3 procedure.

- [ ] **Step 3: Sanity-check (peak true stress must be >= engineering UTS, not a tight match)**

```python
import pandas as pd

for name, uts_lower_bound in [
    ("pan2023b_fig8a_100a.csv", 239.2),
    ("pan2023b_fig8a_140a.csv", 242.3),
    ("pan2023b_fig8a_170a.csv", 233.8),
    ("pan2023b_fig8a_220a.csv", 235.5),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    peak = df["true_stress_MPa"].max()
    assert uts_lower_bound <= peak <= uts_lower_bound + 20, (name, peak)
    print(name, "max true stress", peak)
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 4 `pan2023b_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/pan2023b_fig8a_*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Pan et al. 2023 6061-T6 T-joint true stress-strain curves (Fig 8a)"
```

---

## Task 9: Digitize Cheng et al. 2025 curve (Ti-6Al-4V laser-TIG hybrid, Fig 15)

**Files:**
- Create: `data/digitized_curves/cheng2025_fig15_weld.csv`
- Modify: `data/raw_extracted_specimens.csv` (1 row)

PDF: `research_paper/materials-18-02937.pdf`. Figure 15 — "Strain-stress curve", 2 overlaid
curves: "Base Material" (not needed — excluded per Task 10's base-metal policy) and "Weld
metal" (needed). Axes: Stress (MPa) 0-1000, Strain (mislabeled "mm" in the source figure, but
is actually a strain axis) 0.00-0.20 — treat the axis as a fraction and convert to percent
(×100) same as Task 3, unless when you open the image the tick labels are clearly already in %
(read the actual printed numbers before assuming).

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `cheng2025_ti6al4v_weld` | `cheng2025_fig15_weld.csv` | 870 | 17.1 |

- [ ] **Step 1: Locate the figure**

Find the page containing Figure 15. Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize the "Weld metal" curve**

Follow Task 1's Steps 2-3 procedure. Only digitize the "Weld metal" curve, not "Base Material".

- [ ] **Step 3: Sanity-check**

```python
import pandas as pd

df = pd.read_csv("data/digitized_curves/cheng2025_fig15_weld.csv")
assert abs(df["stress_MPa"].max() - 870) <= 15
assert abs(df["strain_pct"].max() - 17.1) <= 1.0
print("max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file=cheng2025_fig15_weld.csv` for `cheng2025_ti6al4v_weld`.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/cheng2025_fig15_weld.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Cheng et al. 2025 Ti-6Al-4V hybrid weld stress-strain curve (Fig 15)"
```

---

## Task 10: Digitize Rhode et al. 2024 curves (HEA/SS304, Fig 6a/7a)

**Files:**
- Create: `data/digitized_curves/rhode2024_fig6a_cr.csv`
- Create: `data/digitized_curves/rhode2024_fig7a_ht.csv`
- Modify: `data/raw_extracted_specimens.csv` (2 rows)

PDF: `research_paper/s40194-024-01718-4.pdf`. Two separate single-curve figures (each is one
representative cross-weld specimen, not overlaid with the base-metal curves that also appear in
the paper's composite Fig. 5 — use Fig 6a/7a specifically, not Fig 5, since only these two are
single-curve and easiest to calibrate cleanly):
- **Figure 6(a)** — DMW with cold-rolled HEA. Axes: Global engineering stress (MPa) 0-600;
  Global engineering strain (%) 0-~10.
- **Figure 7(a)** — DMW with heat-treated HEA. Axes: same stress range; strain (%) 0-~17-18.

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `rhode2024_hea_ss304_cr` | `rhode2024_fig6a_cr.csv` | 529 | 13 |
| `rhode2024_hea_ss304_ht` | `rhode2024_fig7a_ht.csv` | 580 | 19 |

- [ ] **Step 1: Locate the figures**

Find the pages containing Figure 6 and Figure 7 (panel (a) of each). Note the zero-indexed page
numbers.

- [ ] **Step 2: Extract, crop, and digitize both curves**

Follow Task 1's Steps 2-3 procedure — one figure per row, no curve-color disambiguation needed
since each panel has a single curve.

- [ ] **Step 3: Sanity-check**

```python
import pandas as pd

for name, expected_uts, expected_elong in [
    ("rhode2024_fig6a_cr.csv", 529, 13),
    ("rhode2024_fig7a_ht.csv", 580, 19),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    assert abs(df["strain_pct"].max() - expected_elong) <= 1.0, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 2 `rhode2024_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/rhode2024_fig*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Rhode et al. 2024 HEA/SS304 stress-strain curves (Fig 6a/7a)"
```

---

## Task 11: Digitize Dak et al. 2024/2025 curves (P92/304L high-temp, Fig 3)

**Files:**
- Create: `data/digitized_curves/dak2025b_fig3_25c.csv`
- Create: `data/digitized_curves/dak2025b_fig3_450c.csv`
- Create: `data/digitized_curves/dak2025b_fig3_550c.csv`
- Create: `data/digitized_curves/dak2025b_fig3_650c.csv`
- Create: `data/digitized_curves/dak2025b_fig3_750c.csv`
- Create: `data/digitized_curves/dak2025b_fig3_850c.csv`
- Modify: `data/raw_extracted_specimens.csv` (6 rows)

PDF: `research_paper/s11665-024-09872-y.pdf`. Figure 3 — combined plot, "Engineering stress
(MPa) vs. Engineering strain (%)" for RT and all 5 elevated temperatures (6 curves total).
Axes: strain 0-45%, stress 0-700 MPa. Some curves show serrated/PLC flow (dynamic strain
aging) — expect a jagged, not smooth, digitized trace for the 450°C and 550°C curves; that is
real and should not be smoothed out.

| paper_id | curve_file | expected UTS (MPa) | expected elongation (%) |
|---|---|---|---|
| `dak2025b_p92_304l_25c` | `dak2025b_fig3_25c.csv` | 630 | 34 |
| `dak2025b_p92_304l_450c` | `dak2025b_fig3_450c.csv` | 454 | 14 |
| `dak2025b_p92_304l_550c` | `dak2025b_fig3_550c.csv` | 382 | 15 |
| `dak2025b_p92_304l_650c` | `dak2025b_fig3_650c.csv` | 240 | 8.5 |
| `dak2025b_p92_304l_750c` | `dak2025b_fig3_750c.csv` | 148 | 9.5 |
| `dak2025b_p92_304l_850c` | `dak2025b_fig3_850c.csv` | 50 | 20 |

- [ ] **Step 1: Locate the figure**

Find the page containing Figure 3. Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize all 6 curves**

Follow Task 1's Steps 2-3 procedure. This figure has 6 overlaid curves spanning a wide stress
range (50-630 MPa) — read each curve's color carefully off the legend before digitizing, and
use a tight `color_tolerance` (e.g. 20-25 instead of the default 30) if colors are close, to
avoid one curve's pixels bleeding into another's mask.

- [ ] **Step 3: Sanity-check**

```python
import pandas as pd

for name, expected_uts, expected_elong in [
    ("dak2025b_fig3_25c.csv", 630, 34),
    ("dak2025b_fig3_450c.csv", 454, 14),
    ("dak2025b_fig3_550c.csv", 382, 15),
    ("dak2025b_fig3_650c.csv", 240, 8.5),
    ("dak2025b_fig3_750c.csv", 148, 9.5),
    ("dak2025b_fig3_850c.csv", 50, 20),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    assert abs(df["stress_MPa"].max() - expected_uts) <= 15, name
    assert abs(df["strain_pct"].max() - expected_elong) <= 1.0, name
    print(name, "max stress", df["stress_MPa"].max(), "max strain", df["strain_pct"].max())
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 6 `dak2025b_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/dak2025b_fig3_*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Dak et al. 2024/2025 P92/304L high-temp stress-strain curves (Fig 3)"
```

---

## Task 12: Digitize Pan et al. 2022 curves (6061-T6 T-joint, true stress-strain, Fig 9a/b)

**Files:**
- Create: `data/digitized_curves/pan2022_fig9a_100a.csv`
- Create: `data/digitized_curves/pan2022_fig9a_170a.csv`
- Create: `data/digitized_curves/pan2022_fig9a_220a.csv`
- Create: `data/digitized_curves/pan2022_fig9b_100a.csv`
- Create: `data/digitized_curves/pan2022_fig9b_170a.csv`
- Create: `data/digitized_curves/pan2022_fig9b_220a.csv`
- Modify: `data/raw_extracted_specimens.csv` (6 rows)

PDF: `research_paper/A_Study_on_Welding_Characteristics_Mechanical_Prop.pdf`. This is the
**Metals 2022** Pan et al. paper (a different paper from Task 8's "Pan et al. 2023, Materials"
— check you have the right PDF and the right rows: `pan2022_6061_*`, not `pan2023b_6061_*`).
Two panels, each a **true** stress-true strain plot with 3 overlaid curves (100A/170A/220A):
- **Figure 9(a)** — first specimen geometry ("-1" rows). True strain 0.00-0.20/0.25, true
  stress 0-250 MPa.
- **Figure 9(b)** — second specimen geometry ("-2" rows). Similar axes, check exact printed
  range when you open the image.

Per this plan's Global Constraints, save with columns `true_strain,true_stress_MPa`, same as
Task 8.

| paper_id | curve_file | recorded uts_MPa (lower bound, not a target — see Task 8's rationale) |
|---|---|---|
| `pan2022_6061_100a_1` | `pan2022_fig9a_100a.csv` | 210.7 |
| `pan2022_6061_170a_1` | `pan2022_fig9a_170a.csv` | 226.7 |
| `pan2022_6061_220a_1` | `pan2022_fig9a_220a.csv` | 218.4 |
| `pan2022_6061_100a_2` | `pan2022_fig9b_100a.csv` | 215.2 |
| `pan2022_6061_170a_2` | `pan2022_fig9b_170a.csv` | 216.5 |
| `pan2022_6061_220a_2` | `pan2022_fig9b_220a.csv` | 215.9 |

Same true-vs-engineering-stress caveat as Task 8: these are the recorded engineering `uts_MPa`
values, a lower bound on the true-stress peak, not an independently paper-stated target.

- [ ] **Step 1: Locate the figure**

Find the page containing Figure 9 (panels a and b). Note the zero-indexed page number.

- [ ] **Step 2: Extract, crop, and digitize all 6 curves**

Follow Task 1's Steps 2-3 procedure, applying the `true_strain,true_stress_MPa` column naming
from Task 8. Calibrate panel (a) and panel (b) separately.

- [ ] **Step 3: Sanity-check (peak true stress must be >= engineering UTS, not a tight match)**

```python
import pandas as pd

for name, uts_lower_bound in [
    ("pan2022_fig9a_100a.csv", 210.7),
    ("pan2022_fig9a_170a.csv", 226.7),
    ("pan2022_fig9a_220a.csv", 218.4),
    ("pan2022_fig9b_100a.csv", 215.2),
    ("pan2022_fig9b_170a.csv", 216.5),
    ("pan2022_fig9b_220a.csv", 215.9),
]:
    df = pd.read_csv(f"data/digitized_curves/{name}")
    peak = df["true_stress_MPa"].max()
    assert uts_lower_bound <= peak <= uts_lower_bound + 20, (name, peak)
    print(name, "max true stress", peak)
```

- [ ] **Step 4: Update the raw specimen CSV**

Set `has_curve=true` and `curve_file` for the 6 `pan2022_6061_*` rows per the table.

- [ ] **Step 5: Delete intermediates and commit**

```bash
git add data/digitized_curves/pan2022_fig9*.csv data/raw_extracted_specimens.csv
git commit -m "data: digitize Pan et al. 2022 6061-T6 T-joint true stress-strain curves (Fig 9a/b)"
```

---

## Task 13: Regenerate the final dataset and report

**Files:**
- Modify: `data/dataset.csv`
- Modify: `reports/dataset_report.md`

**Interfaces:**
- Consumes: `src.features.build_dataset.build_dataset(raw_csv_path, materials_ref_path, output_path) -> pandas.DataFrame` and `src.evaluate.dataset_report.generate_dataset_report(dataset_csv_path, output_path) -> None` (both already implemented and committed on `master`).

- [ ] **Step 1: Confirm the full test suite still passes**

Run: `pytest -v`
Expected: all tests pass (unchanged from `master` — this plan doesn't touch any test file,
only data files).

- [ ] **Step 2: Regenerate the dataset and report**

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

- [ ] **Step 3: Verify the curve count**

```python
import pandas as pd

df = pd.read_csv("data/dataset.csv")
print("rows with has_curve=True:", df["has_curve"].sum())
```

Expected: 2 (from the base plan's Task 9) + 41 (from Tasks 1-12 above) = 43, unless a row was
skipped in an earlier task's self-review (e.g. a curve/row that failed the sanity check and was
correctly left `has_curve=false` rather than forced through) — if the number differs, explain
why in this task's report rather than silently accepting it.

- [ ] **Step 4: Commit**

```bash
git add data/dataset.csv reports/dataset_report.md
git commit -m "data: regenerate dataset.csv and report with batch-2 digitized curves"
```

---

## Self-Review Notes

- **Spec coverage:** all 12 papers and all ~41 curves identified during this plan's brainstorm
  are covered by Tasks 1-12; Task 13 closes the loop by regenerating the deliverable the base
  plan's Task 11 already established the format for.
- **Placeholder scan:** bracketed placeholders (`<fig23c_page>`, `<x_pixel_at_0>`, etc.) appear
  only for values that cannot be known until the implementer physically opens the extracted
  page image — this is the same pattern the base plan's own Task 9 used and is not a deferred
  design decision, just an unavoidable "read this specific real artifact" step.
  Task 2 (Ji et al. 2023, a large PDF) references the base plan's Task 10 progress notes for a
  known workaround rather than repeating it verbatim, since that workaround (pdftotext +
  targeted page rendering) is operational advice, not a design decision this plan needs to own.
- **Type consistency:** every task's sanity-check code and CSV column names
  (`strain_pct,stress_MPa` for engineering curves; `true_strain,true_stress_MPa` for the two
  true-stress-strain papers) are used consistently across all 12 digitization tasks and Task 13.
