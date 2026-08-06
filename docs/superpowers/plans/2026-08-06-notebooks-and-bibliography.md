# Notebooks and Bibliography Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the four exploratory notebooks promised in the 2026-07-03 spec's repo layout, and the IEEE-numbered bibliography the thesis chapters will cite.

**Architecture:** Notebooks are *generated*, not hand-authored: cell content lives in plain Python modules under `notebooks/content/`, and `notebooks/build.py` assembles and executes them with `nbformat` + `nbclient`, committing the result with outputs. That keeps them regenerable after the corpus grows, which hand-authored notebooks are not — and this project's central rule is that no number is hand-written. The bibliography is a curated CSV of citation data plus a formatting module, so that numbering is deterministic and a test can assert every data-contributing paper is cited.

**Tech Stack:** Python 3.10, `nbformat`, `nbclient`, `ipykernel` (new), pandas, matplotlib, pymupdf (already present, for reading the PDFs).

## Global Constraints

- Interpreter: `C:\btp-venv\Scripts\python.exe`. Run everything from the repo root with `PYTHONPATH=.` set, e.g. `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`. Do NOT use the repo's `.venv` — it is incomplete.
- **Notebooks import from `src/`; they never re-implement pipeline logic.** A notebook that recomputes something `src/` already computes is a defect, because the two will diverge.
- **No number is typed into a notebook or a chapter.** Every figure comes from executing code against the committed data and models.
- Reconstructed elastic branches must never be described as measured. 14 of 43 curves have one, flagged in `data/curve_cleaning_log.csv`.
- The σ_f figure **0.708** is scored against *measured* UTS and is an upper bound, never an end-to-end result — at inference the scale is predicted UTS.
- `research_paper/` is **gitignored**: the PDFs are not in the repo. The bibliography is built by reading them locally; only the curated CSV and generated references file are committed.
- There are **35 data-contributing papers** (`paper_group()` over the modeling table) out of 47 items in `research_paper/`. Papers used only as background are cited too, but marked differently.
- Docstrings and markdown explain *why* a decision was taken and cite the measurement that justified it. Match the register of `src/models/curve.py` — this project's prose is unusually substantive and the thesis is written from it.
- Do not modify anything under `data/` except the new `data/references.csv`, and do not modify `models/`.

## File Structure

| Path | Responsibility |
|---|---|
| `notebooks/build.py` | Assemble and execute notebooks; CLI entry point |
| `notebooks/content/__init__.py` | Registry mapping notebook filename → content module |
| `notebooks/content/dataset_exploration.py` | `CELLS` for notebook 01 |
| `notebooks/content/curve_conditioning.py` | `CELLS` for notebook 02 |
| `notebooks/content/model_diagnostics.py` | `CELLS` for notebook 03 |
| `notebooks/content/prediction_demo.py` | `CELLS` for notebook 04 |
| `notebooks/0*.ipynb` | Generated, committed **with outputs** |
| `data/references.csv` | Curated citation data, one row per cited work |
| `src/evaluate/bibliography.py` | IEEE formatting, deterministic numbering, `paper_key` → number map |
| `reports/thesis/07-references.md` | Generated references chapter |
| `tests/notebooks/test_build.py` | Cell-contract and assembly tests |
| `tests/evaluate/test_bibliography.py` | Coverage, format and numbering tests |

---

### Task 1: Notebook build harness

**Files:**
- Create: `notebooks/build.py`, `notebooks/content/__init__.py`, `tests/notebooks/__init__.py`, `tests/notebooks/test_build.py`
- Modify: `requirements.txt`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `notebooks.build.assemble(cells: list[tuple[str, str]]) -> nbformat.NotebookNode` — builds a notebook without executing it.
  - `notebooks.build.build_notebook(name: str, cells: list[tuple[str, str]], execute: bool = True) -> str` — assembles, optionally executes, writes `notebooks/<name>.ipynb`, returns the path.
  - `notebooks.content.NOTEBOOKS: dict[str, str]` — maps output stem (e.g. `"01_dataset_exploration"`) to the content module name (e.g. `"dataset_exploration"`).
  - `notebooks.content.load_cells(module_name: str) -> list[tuple[str, str]]` — imports the module and returns its `CELLS`.
  - Every content module exposes `CELLS: list[tuple[str, str]]` where the first element is `"md"` or `"code"`.

- [ ] **Step 1: Add the dependencies**

Append to `requirements.txt`, keeping the existing one-per-line style:

```
nbformat>=5.9
nbclient>=0.9
ipykernel>=6.29
```

Install them:

```bash
/c/btp-venv/Scripts/python.exe -m pip install "nbformat>=5.9" "nbclient>=0.9" "ipykernel>=6.29"
```

- [ ] **Step 2: Write the failing test**

Create `tests/notebooks/__init__.py` (empty) and `tests/notebooks/test_build.py`:

```python
"""The notebook build contract.

Notebooks here are generated rather than hand-authored, because a hand-authored
notebook goes stale silently the next time the corpus grows -- and this project's
central rule is that no number is hand-written. These tests cover assembly and the
cell contract; execution is verified by running the build, which is slow enough that
it does not belong in the suite.
"""

import pytest

from notebooks import build
from notebooks.content import NOTEBOOKS, load_cells


class TestAssemble:
    def test_markdown_and_code_cells_keep_their_order(self):
        notebook = build.assemble([("md", "# Title"), ("code", "x = 1"), ("md", "end")])
        assert [c.cell_type for c in notebook.cells] == ["markdown", "code", "markdown"]
        assert notebook.cells[1].source == "x = 1"

    def test_rejects_an_unknown_cell_kind(self):
        with pytest.raises(ValueError, match="unknown cell kind"):
            build.assemble([("prose", "oops")])

    def test_rejects_an_empty_notebook(self):
        """An empty notebook would build and commit silently."""
        with pytest.raises(ValueError, match="no cells"):
            build.assemble([])

    def test_declares_a_kernel_so_it_renders_without_one(self):
        notebook = build.assemble([("md", "# Title")])
        assert notebook.metadata["kernelspec"]["name"] == "python3"


class TestContentRegistry:
    def test_registers_the_four_promised_notebooks(self):
        assert set(NOTEBOOKS) == {
            "01_dataset_exploration",
            "02_curve_conditioning",
            "03_model_diagnostics",
            "04_prediction_demo",
        }

    @pytest.mark.parametrize("stem", sorted(NOTEBOOKS))
    def test_every_notebook_has_loadable_cells(self, stem):
        cells = load_cells(NOTEBOOKS[stem])
        assert cells, f"{stem} has no cells"

    @pytest.mark.parametrize("stem", sorted(NOTEBOOKS))
    def test_every_cell_declares_a_valid_kind(self, stem):
        for kind, source in load_cells(NOTEBOOKS[stem]):
            assert kind in {"md", "code"}, f"{stem}: bad kind {kind!r}"
            assert isinstance(source, str) and source.strip()

    @pytest.mark.parametrize("stem", sorted(NOTEBOOKS))
    def test_opens_with_a_markdown_title(self, stem):
        kind, source = load_cells(NOTEBOOKS[stem])[0]
        assert kind == "md" and source.lstrip().startswith("# ")

    @pytest.mark.parametrize("stem", sorted(NOTEBOOKS))
    def test_every_code_cell_compiles(self, stem):
        """A syntax error would otherwise surface only during a slow build."""
        for index, (kind, source) in enumerate(load_cells(NOTEBOOKS[stem])):
            if kind == "code":
                compile(source, f"{stem}[{index}]", "exec")
```

- [ ] **Step 3: Run test to verify it fails**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/notebooks/test_build.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'notebooks'`

- [ ] **Step 4: Write the harness**

Create `notebooks/__init__.py` (empty) and `notebooks/build.py`:

```python
"""Assemble and execute the exploratory notebooks from plain Python cell lists.

Generated rather than hand-authored on purpose. These notebooks quote counts, scores
and figures measured from the dataset and the trained models, and a hand-authored
notebook has no way to notice when those move -- it just keeps displaying last year's
numbers. Regenerating is one command, so the same rule the report follows applies
here: nothing is typed in that could be computed.

Usage:
    python -m notebooks.build             # build and execute all four
    python -m notebooks.build --no-exec   # assemble only, for a fast syntax check
    python -m notebooks.build 03          # build one, matched by filename prefix
"""

from __future__ import annotations

import argparse
import os

import nbformat
from nbclient import NotebookClient

NOTEBOOK_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(NOTEBOOK_DIR)

# Generous: notebook 03 fits every model and computes SHAP three times.
EXECUTE_TIMEOUT_S = 1800


def assemble(cells: list[tuple[str, str]]) -> nbformat.NotebookNode:
    """Build an unexecuted notebook from ``(kind, source)`` pairs."""
    if not cells:
        raise ValueError("no cells: refusing to build an empty notebook")

    notebook = nbformat.v4.new_notebook()
    for kind, source in cells:
        if kind == "md":
            notebook.cells.append(nbformat.v4.new_markdown_cell(source))
        elif kind == "code":
            notebook.cells.append(nbformat.v4.new_code_cell(source))
        else:
            raise ValueError(f"unknown cell kind {kind!r}")

    # Declared so the committed notebook renders on GitHub and in nbviewer without a
    # kernel installed, which is the point of committing outputs at all.
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python"}
    return notebook


def build_notebook(
    name: str, cells: list[tuple[str, str]], execute: bool = True
) -> str:
    """Assemble, optionally execute, and write ``notebooks/<name>.ipynb``."""
    notebook = assemble(cells)

    if execute:
        # Executed from the repo root so that relative paths like "data/dataset.csv"
        # resolve the same way they do everywhere else in the project.
        client = NotebookClient(
            notebook,
            timeout=EXECUTE_TIMEOUT_S,
            kernel_name="python3",
            resources={"metadata": {"path": REPO_ROOT}},
        )
        client.execute()

    path = os.path.join(NOTEBOOK_DIR, f"{name}.ipynb")
    nbformat.write(notebook, path)
    return path


def main() -> None:
    from notebooks.content import NOTEBOOKS, load_cells

    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", nargs="?", help="build only notebooks starting with this")
    parser.add_argument("--no-exec", action="store_true", help="assemble without executing")
    arguments = parser.parse_args()

    chosen = sorted(
        stem for stem in NOTEBOOKS
        if arguments.prefix is None or stem.startswith(arguments.prefix)
    )
    if not chosen:
        raise SystemExit(f"no notebook matches {arguments.prefix!r}")

    for stem in chosen:
        path = build_notebook(
            stem, load_cells(NOTEBOOKS[stem]), execute=not arguments.no_exec
        )
        state = "assembled" if arguments.no_exec else "executed"
        print(f"{state} {os.path.relpath(path, REPO_ROOT)}")


if __name__ == "__main__":
    main()
```

Create `notebooks/content/__init__.py`:

```python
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
}


def load_cells(module_name: str) -> list[tuple[str, str]]:
    """The CELLS list from one content module."""
    module = importlib.import_module(f"notebooks.content.{module_name}")
    return module.CELLS
```

Create the four content modules as stubs, each containing only a title cell for now — later tasks fill them:

```python
# notebooks/content/dataset_exploration.py
"""Cells for 01_dataset_exploration.ipynb."""

CELLS = [
    ("md", "# 1. Dataset exploration\n\nFilled in Task 2."),
]
```

Repeat that shape for `curve_conditioning.py` ("# 2. Curve conditioning"), `model_diagnostics.py` ("# 3. Model diagnostics"), and `prediction_demo.py` ("# 4. Prediction demo"), each with its own `"Filled in Task N."` line.

- [ ] **Step 5: Run the tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/notebooks/test_build.py -v`
Expected: PASS, all of them.

- [ ] **Step 6: Verify assembly and execution both work**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m notebooks.build --no-exec
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m notebooks.build 01
```
Expected: the first prints four `assembled …` lines; the second prints `executed notebooks/01_dataset_exploration.ipynb`. If the second fails with a missing kernel, run `/c/btp-venv/Scripts/python.exe -m ipykernel install --user --name python3` and retry.

- [ ] **Step 7: Run the full suite and commit**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`
Expected: 305 + the new tests, all green.

```bash
git add requirements.txt notebooks/ tests/notebooks/
git commit -m "feat: generated-notebook harness

Notebooks are assembled from plain Python cell lists and executed with nbclient,
rather than hand-authored. A hand-authored notebook cannot notice when the counts
and scores it displays move, and this project's rule is that nothing is typed in
that could be computed -- the report already works this way.

Cell content lives in notebooks/content/ so prose and code are reviewable in a
diff instead of buried in .ipynb JSON."
```

---

### Task 2: Notebook 01 — dataset exploration

**Files:**
- Modify: `notebooks/content/dataset_exploration.py`
- Create (generated): `notebooks/01_dataset_exploration.ipynb`

**Interfaces:**
- Consumes: `build_notebook`, `CELLS` contract from Task 1.
- Produces: nothing later tasks import.

**What this notebook answers:** where the 227 rows and 43 curves come from, what is covered and what is thin, and which targets are available on how many papers.

- [ ] **Step 1: Write the cells**

Replace `CELLS` in `notebooks/content/dataset_exploration.py`. Use exactly these code cells; write each markdown cell to the stated requirement in your own prose, 80–150 words unless noted.

```python
"""Cells for 01_dataset_exploration.ipynb."""

_INTRO = """# 1. Dataset exploration

Where the data comes from, what it covers, and where it is thin.
"""

_SETUP = """\
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import pandas as pd

from src.features.targets import build_modeling_table, target_availability
from src.models.scalar import paper_group

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 40)

frame = build_modeling_table(output_path=None)
papers = paper_group(frame)
print(f"{len(frame)} specimen rows from {papers.nunique()} papers")
print(f"{frame['curve_file'].notna().sum()} rows carry a digitized curve")
"""

_COVERAGE = """\
coverage = (
    frame.assign(paper=papers)
    .groupby("alloy_family")
    .agg(rows=("alloy_family", "size"),
         papers=("paper", "nunique"),
         with_uts=("uts_MPa", "count"),
         with_curve=("curve_file", "count"))
    .sort_values("rows", ascending=False)
)
coverage
"""

_TEMPERATURE = """\
figure, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].hist(frame["test_temp_C"].dropna(), bins=24, color="#2c3e50")
axes[0].set_xlabel("test temperature (C)")
axes[0].set_ylabel("specimens")
axes[0].set_title("Test temperature")

frame["tig_variant"].value_counts().plot.barh(ax=axes[1], color="#c0392b")
axes[1].set_xlabel("specimens")
axes[1].set_title("TIG variant")

frame["post_weld_condition"].value_counts().plot.barh(ax=axes[2], color="#16a085")
axes[2].set_xlabel("specimens")
axes[2].set_title("Post-weld condition")

figure.tight_layout()
"""

_AVAILABILITY = """\
from src.features.targets import ALL_TARGETS

availability = target_availability(frame)
availability
"""

_MISSINGNESS = """\
provenance = [c for c in frame.columns if c.endswith("_is_imputed")]
imputed = (
    frame[provenance].sum().sort_values(ascending=False)
    .rename("rows_imputed").to_frame()
)
imputed["pct"] = (100 * imputed["rows_imputed"] / len(frame)).round(1)
imputed[imputed["rows_imputed"] > 0]
"""

_CORRELATION = """\
numeric = frame.select_dtypes("number")
interesting = [
    "current_A", "voltage_V", "travel_speed_mm_min", "heat_input_kJ_mm",
    "thickness_mm", "n_passes", "test_temp_C", "E_GPa",
    "base_uts_MPa", "uts_MPa", "yield_MPa", "uniform_strain_pct",
]
present = [c for c in interesting if c in numeric.columns]

figure, axis = plt.subplots(figsize=(9, 7.5))
matrix = numeric[present].corr()
image = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
axis.set_xticks(range(len(present)))
axis.set_xticklabels(present, rotation=90, fontsize=8)
axis.set_yticks(range(len(present)))
axis.set_yticklabels(present, fontsize=8)
figure.colorbar(image, ax=axis, shrink=0.8)
axis.set_title("Feature and target correlation")
figure.tight_layout()
"""

_GROUPS = """\
per_paper = (
    frame.assign(paper=papers)
    .groupby("paper")
    .agg(rows=("paper", "size"), curves=("curve_file", "count"),
         alloys=("alloy_family", "nunique"))
    .sort_values("rows", ascending=False)
)
print(f"largest single paper contributes {per_paper['rows'].max()} of {len(frame)} rows")
per_paper.head(15)
"""

CELLS = [
    ("md", _INTRO),
    ("md", _WHAT_THE_CORPUS_IS),
    ("code", _SETUP),
    ("md", _WHY_PER_PAPER),
    ("code", _COVERAGE),
    ("md", _WHAT_DOMINATES),
    ("code", _TEMPERATURE),
    ("md", _WHY_SOME_TARGETS),
    ("code", _AVAILABILITY),
    ("md", _IMPUTATION_CONVENTION),
    ("code", _MISSINGNESS),
    ("md", _CORRELATION_CAVEAT),
    ("code", _CORRELATION),
    ("md", _WHY_LEAVE_ONE_PAPER_OUT),
    ("code", _GROUPS),
    ("md", _COVERAGE_LIMITS),
]
```

Define each `_UPPER_CASE` markdown constant as a module-level string, alongside the code constants, meeting the requirement below. They are named rather than left blank deliberately: an unfilled cell is then a `NameError` at build time instead of a notebook that ships a placeholder.

| constant | requirement |
|---|---|
| `_WHAT_THE_CORPUS_IS` | What the corpus is — specimens transcribed from published TIG-welding papers, plus curves digitized from their figures — and that `research_paper/` is not committed, so the notebook reads the assembled tables under `data/`. |
| `_WHY_PER_PAPER` | Why coverage is reported per alloy *family* and per *paper* rather than per row, naming the grouped-CV consequence: 50 of the 227 rows come from one paper, so row counts overstate independence. |
| `_WHAT_DOMINATES` | What a reader should look for — that room-temperature as-welded DC-TIG dominates, so every conclusion about pulsed, PWHT or elevated temperature rests on a narrower slice. |
| `_WHY_SOME_TARGETS` | That this table is why some targets are modelled and others are not, and that the working minimum for grouped CV here is roughly 10 papers. |
| `_IMPUTATION_CONVENTION` | The `<field>_is_imputed` convention — every imputed value carries a paired boolean, so a reader can always tell a measurement from a fill. |
| `_CORRELATION_CAVEAT` | That `E_GPa` correlates with strength because it is *looked up from alloy family* and temperature-corrected, not because stiffness drives strength. Cross-reference the SHAP caveat in `reports/final_report.md`. |
| `_WHY_LEAVE_ONE_PAPER_OUT` | Why leave-one-paper-out is the only defensible split here, with the near-twin-specimen argument: several papers contribute 4–6 curves from one figure differing in a single parameter. |
| `_COVERAGE_LIMITS` | ~120 words. The three coverage facts that most limit the project: one paper contributing 50 rows, curve-derived targets resting on 13 papers, and repair-condition and maraging coverage resting on 3 and 1 papers. |

- [ ] **Step 2: Build and execute**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m notebooks.build 01
```
Expected: `executed notebooks/01_dataset_exploration.ipynb`, no traceback.

- [ ] **Step 3: Verify every code cell produced output**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -c "
import nbformat
nb = nbformat.read('notebooks/01_dataset_exploration.ipynb', as_version=4)
code = [c for c in nb.cells if c.cell_type == 'code']
empty = [i for i, c in enumerate(code) if not c.outputs]
errors = [o for c in code for o in c.outputs if o.output_type == 'error']
print(f'{len(code)} code cells, {len(empty)} without output, {len(errors)} errors')
assert not errors, errors[0]
"
```
Expected: `0 errors`. A cell without output is acceptable only if it genuinely produces none; check any that are reported.

- [ ] **Step 4: Read the executed notebook and sanity-check the numbers**

Confirm the printed row and paper counts read **227 rows from 35 papers** and **43 rows carry a digitized curve**. A mismatch means the notebook is reading a different table than the report does — investigate rather than adjusting the prose.

- [ ] **Step 5: Run the suite and commit**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/notebooks -q`
Expected: PASS.

```bash
git add notebooks/content/dataset_exploration.py notebooks/01_dataset_exploration.ipynb
git commit -m "docs: notebook 01, dataset coverage and where it is thin

Reports coverage per paper as well as per row, because one paper contributes 50
of the 227 rows and row counts overstate how much independent evidence there is.
States the E_GPa correlation caveat up front so the correlation matrix is not read
as stiffness driving strength."
```

---

### Task 3: Notebook 02 — curve conditioning

**Files:**
- Modify: `notebooks/content/curve_conditioning.py`
- Create (generated): `notebooks/02_curve_conditioning.ipynb`

**Interfaces:**
- Consumes: Task 1's harness.
- Produces: nothing later tasks import.

**Why this notebook matters most:** it carries the project's most consequential data finding — the source figures plot crosshead displacement, so their elastic regions are fixture compliance, not specimen strain. Everything about the analytic elastic branch follows from it.

- [ ] **Step 1: Write the cells**

Replace `CELLS` in `notebooks/content/curve_conditioning.py`:

```python
"""Cells for 02_curve_conditioning.ipynb."""

_INTRO = """# 2. Curve conditioning

What Stage 0 does to each digitized curve, and the finding that forced its design.
"""

_SETUP = """\
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = pd.read_csv("data/curve_cleaning_log.csv")
descriptors = pd.read_csv("data/curve_descriptors.csv")
print(f"{len(log)} curves conditioned")
print(f"{int(log['elastic_reconstructed'].sum())} had an elastic branch reconstructed")
print(f"{int((log['convention'] == 'true').sum())} were true-stress and were converted")
"""

_STEPS = """\
counts = log[[
    "n_negative_strain_dropped", "n_duplicate_strain_dropped",
    "n_axis_tail_dropped", "n_rupture_plunge_dropped",
    "n_override_tail_dropped", "n_spikes_dropped",
]].sum().sort_values(ascending=False)

summary = counts.rename("points_removed").to_frame()
summary["curves_affected"] = [
    int((log[c] > 0).sum()) for c in summary.index
]
summary
"""

_COMPLIANCE = """\
# The finding that shaped Stage 0: apparent modulus against the handbook value.
usable = descriptors[descriptors["apparent_E_ratio"].notna()]
ratio = usable["apparent_E_ratio"]

print(f"{len(usable)} curves have a measurable elastic slope")
print(f"apparent / handbook modulus: median {ratio.median():.3f}, max {ratio.max():.3f}")
print(f"papers involved: {usable['paper_id'].str.replace(r'_.*', '', regex=True).nunique()}")

figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].hist(ratio, bins=20, color="#c0392b")
axes[0].axvline(1.0, color="#2c3e50", ls="--", lw=2, label="handbook value")
axes[0].set_xlabel("apparent E / handbook E")
axes[0].set_ylabel("curves")
axes[0].legend()
axes[0].set_title("Apparent modulus is far too low")

axes[1].scatter(usable["E_GPa"], usable["apparent_E_GPa"], color="#2c3e50")
limit = float(usable["E_GPa"].max()) * 1.05
axes[1].plot([0, limit], [0, limit], "--", color="#c0392b", label="1:1")
axes[1].set_xlabel("handbook E (GPa)")
axes[1].set_ylabel("apparent E from the figure (GPa)")
axes[1].legend()
axes[1].set_title("Every point sits far below 1:1")

figure.tight_layout()
"""

_BEFORE_AFTER = """\
from src.curves.clean import load_raw_curve, clean_curve

examples = log.nlargest(3, "n_spikes_dropped")["name"].tolist()

figure, axes = plt.subplots(1, len(examples), figsize=(5.2 * len(examples), 4))
for axis, name in zip(np.atleast_1d(axes).ravel(), examples):
    raw = load_raw_curve(name)
    cleaned = pd.read_csv(f"data/curves_clean/{name}")
    axis.plot(raw["strain_pct"], raw["stress_MPa"], ".", ms=3,
              color="#bdc3c7", label="as digitized")
    axis.plot(cleaned["strain_pct"], cleaned["stress_MPa"], "-", lw=2,
              color="#c0392b", label="conditioned")
    axis.set_title(name.replace(".csv", ""), fontsize=9)
    axis.set_xlabel("strain (%)")
    axis.set_ylabel("stress (MPa)")
    axis.legend(fontsize=8)
figure.tight_layout()
"""

_RECONSTRUCTED = """\
# A reconstructed elastic branch, shown as reconstructed.
from src.curves.clean import ELASTIC_GRID_POINTS

flagged = log[log["elastic_reconstructed"]].iloc[0]
name = flagged["name"]
cleaned = pd.read_csv(f"data/curves_clean/{name}")

# The reconstructed span is exactly the grid's elastic block, not a guess: the
# normalized grid devotes its first ELASTIC_GRID_POINTS points to that region.
mask = cleaned.index < ELASTIC_GRID_POINTS

figure, axis = plt.subplots(figsize=(7, 5))
axis.plot(cleaned["strain_pct"], cleaned["stress_MPa"], "-", lw=2,
          color="#2c3e50", label="conditioned curve")
axis.plot(cleaned.loc[mask, "strain_pct"], cleaned.loc[mask, "stress_MPa"],
          "-", lw=4, alpha=0.5, color="#c0392b",
          label="SYNTHETIC: reconstructed, not measured")
axis.set_xlabel("strain (%)")
axis.set_ylabel("stress (MPa)")
axis.set_title(f"{name.replace('.csv', '')} — elastic branch is analytic")
axis.legend()
figure.tight_layout()
"""

_QUALITY = """\
quality = pd.DataFrame({
    "roughness": log["roughness"],
    "peak_error_pct": 100 * (log["peak_stress_MPa"] - log["reported_uts_MPa"]).abs()
                      / log["reported_uts_MPa"],
})
print(quality.describe().round(4))
print()
print("curves whose traced peak is more than 5 % from the reported UTS:")
log.assign(err=quality["peak_error_pct"]).nlargest(3, "err")[
    ["name", "peak_stress_MPa", "reported_uts_MPa", "err"]
]
"""

CELLS = [
    ("md", _INTRO),
    ("md", _WHAT_STAGE_0_RECEIVES),
    ("code", _SETUP),
    ("md", _EVERY_STEP_IS_LOGGED),
    ("code", _STEPS),
    ("md", _THE_COMPLIANCE_FINDING),
    ("code", _COMPLIANCE),
    ("md", _WHAT_THE_OVERLAY_SHOWS),
    ("code", _BEFORE_AFTER),
    ("md", _SYNTHETIC_NOT_MEASURED),
    ("code", _RECONSTRUCTED),
    ("md", _ACCEPTANCE_MEASURES),
    ("code", _QUALITY),
    ("md", _THE_UNRESOLVED_CASE),
]
```

Define each markdown constant to its requirement:

| constant | requirement |
|---|---|
| `_WHAT_STAGE_0_RECEIVES` | What Stage 0 receives — points traced from published figures — and why raw traced points cannot be used directly: tracing noise, axis artifacts, mixed stress conventions. |
| `_EVERY_STEP_IS_LOGGED` | That each conditioning step is logged per curve in `data/curve_cleaning_log.csv`, so any transformation is auditable back to the curve it was applied to. |
| `_THE_COMPLIANCE_FINDING` | **~180 words, the most important cell in the notebook.** State the finding: apparent modulus is a median ~0.11× the handbook value across the curves with a measurable elastic slope, because these papers plot crosshead displacement, which includes load-train compliance. Then the three consequences — E and σ_y come from papers and handbooks rather than the figure; the predicted elastic branch is analytic; and curve error is scored on the plastic region only, because scoring the elastic region would reward reproducing an artifact. |
| `_WHAT_THE_OVERLAY_SHOWS` | What the two series are, and that the conditioned curve is a LOWESS fit on a shared 200-point normalized grid rather than the raw points. |
| `_SYNTHETIC_NOT_MEASURED` | That 14 of 43 curves lack usable elastic data and carry an analytically reconstructed branch, that they are flagged in the cleaning log, and — explicitly — that this region must never be presented as measured. |
| `_ACCEPTANCE_MEASURES` | The two acceptance measures: roughness against its 0.0015 target, and traced peak against reported UTS. |
| `_THE_UNRESOLVED_CASE` | Name `rhode2024_fig6a_cr`, whose traced peak sits about 10 % below its reported UTS, and state it is flagged rather than adjusted. |

- [ ] **Step 2: Check the two `src` functions the cells call actually exist**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -c "
from src.curves.clean import load_raw_curve, clean_curve
print('both importable')
"
```
If either name differs, find the real one with `grep -n '^def ' src/curves/clean.py` and use it — do not re-implement raw-curve loading in the notebook. If no loader for raw curves is exported, read `data/digitized_curves/<name>` with `pd.read_csv` instead and say so in the markdown.

- [ ] **Step 3: Build and execute**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m notebooks.build 02
```

- [ ] **Step 4: Verify outputs and the headline number**

Run the same output-check snippet as Task 2 Step 3 against `notebooks/02_curve_conditioning.ipynb`. Then confirm the printed median apparent/handbook ratio is ≈ **0.11** and the curve count with a measurable slope is **34**. Those are the figures the report and README quote; a mismatch is a real inconsistency, not a prose problem.

- [ ] **Step 5: Commit**

```bash
git add notebooks/content/curve_conditioning.py notebooks/02_curve_conditioning.ipynb
git commit -m "docs: notebook 02, curve conditioning and the compliance finding

Carries the project's most consequential data finding with the evidence beside
it: apparent modulus is a median 0.11x the handbook value across 34 curves,
because the source figures plot crosshead displacement. That is why E and yield
come from handbooks, why the predicted elastic branch is analytic, and why curve
error is scored on the plastic region only.

Shows a reconstructed elastic branch explicitly labelled synthetic, since 14 of
43 curves have one and the distinction must survive into the thesis."
```

---

### Task 4: Notebook 03 — model diagnostics

**Files:**
- Modify: `notebooks/content/model_diagnostics.py`
- Create (generated): `notebooks/03_model_diagnostics.ipynb`

**Interfaces:**
- Consumes: Task 1's harness.
- Produces: nothing later tasks import.

**Note:** this is the slow notebook — it fits every model and computes SHAP three times. Expect several minutes.

- [ ] **Step 1: Write the cells**

Replace `CELLS` in `notebooks/content/model_diagnostics.py`:

```python
"""Cells for 03_model_diagnostics.ipynb."""

_INTRO = """# 3. Model diagnostics

Per-target accuracy, residual behaviour, feature attributions, and the three-route
comparison behind the derived fracture-strength anchor.
"""

_SETUP = """\
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.features.targets import build_modeling_table
from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.curve_bakeoff import ANCHOR_MODELS, FITTED_ANCHORS

frame = build_modeling_table(output_path=None)
comparison = pd.read_csv("reports/scalar_model_comparison.csv")

print("fitted anchors:", FITTED_ANCHORS)
print(f"derived: fracture_MPa = uts_MPa x {POST_UTS_DROP_RATIO}")
print(f"derived: fracture_strain_pct = uniform_strain_pct / {UNIFORM_TO_FRACTURE_STRAIN_RATIO}")
"""

_FLOOR = """\
real = comparison[comparison["model"] != "Mean predictor"]
floor = comparison[comparison["model"] == "Mean predictor"][["target", "r2"]]
floor = floor.rename(columns={"r2": "floor_r2"})

best = (real.sort_values("r2", ascending=False)
        .groupby("target", as_index=False).first()
        .merge(floor, on="target"))
best["beats_floor"] = best["r2"] > best["floor_r2"]
best.sort_values("r2", ascending=False)[
    ["target", "model", "route", "r2", "floor_r2", "beats_floor", "n", "n_papers"]
].round(3)
"""

_FLOOR_FIGURE = """\
ordered = best.sort_values("r2")
positions = np.arange(len(ordered))

figure, axis = plt.subplots(figsize=(9, 7))
axis.barh(positions, ordered["r2"], color=[
    "#16a085" if beat else "#c0392b" for beat in ordered["beats_floor"]
])
axis.plot(ordered["floor_r2"], positions, "k|", ms=14, label="mean-predictor floor")
axis.set_yticks(positions)
axis.set_yticklabels(ordered["target"], fontsize=9)
axis.axvline(0, color="#2c3e50", lw=1)
axis.set_xlabel("cross-validated R-squared")
axis.set_title("Every target against its own floor (green = earns inclusion)")
axis.legend()
figure.tight_layout()
"""

_FRACTURE_ROUTES = """\
from src.models.scalar import evaluate_absolute_target, evaluate_constant_ratio_route

routes = evaluate_absolute_target(frame, "fracture_MPa")
constant = evaluate_constant_ratio_route(frame, "fracture_MPa")

print("regression routes, best of each:")
for route in ["direct", "indirect"]:
    subset = routes[(routes["route"] == route) & (routes["model"] != "Mean predictor")]
    print(f"  {route:9} R2 {subset['r2'].max():.3f}")
mean_floor = routes[routes["model"] == "Mean predictor"]["r2"].iloc[0]
print(f"  {'floor':9} R2 {mean_floor:.3f}")
print()
print(f"shipped constant ratio: R2 {constant['r2']:.3f}, MAE {constant['mae']:.1f} MPa, "
      f"{constant['n_violations']} rows with sigma_f > sigma_u")
print("NOTE: scored against MEASURED UTS, so an upper bound -- at inference the")
print("      scale is predicted UTS.")
"""

_RATIO_UNLEARNABLE = """\
ratio_scores = comparison[comparison["target"] == "post_uts_drop_ratio"]
print(ratio_scores[["model", "r2", "rmse", "mae"]].round(3).to_string(index=False))

descriptors = pd.read_csv("data/curve_descriptors.csv")
values = descriptors["post_uts_drop_ratio"].dropna()

figure, axis = plt.subplots(figsize=(7, 4.5))
axis.hist(values, bins=18, color="#2c3e50")
axis.axvline(values.median(), color="#c0392b", ls="--", lw=2,
             label=f"median {values.median():.3f} (shipped)")
axis.set_xlabel("post-UTS drop ratio, sigma_f / sigma_u")
axis.set_ylabel("curves")
axis.set_title(f"sd {values.std():.3f} over {values.min():.3f}-{values.max():.3f}")
axis.legend()
figure.tight_layout()
"""

_RESIDUALS = """\
from src.models.scalar import cross_validate_target

targets = ["joint_efficiency_uts", "joint_efficiency_yield", "uniform_strain_pct"]
models = {"joint_efficiency_uts": "LightGBM",
          "joint_efficiency_yield": "LightGBM",
          "uniform_strain_pct": "RandomForest"}

figure, axes = plt.subplots(2, len(targets), figsize=(5 * len(targets), 8))
for column, target in enumerate(targets):
    out = cross_validate_target(frame, target, models[target])
    actual, predicted = out["actual"], out["predicted"]

    top = axes[0, column]
    top.scatter(actual, predicted, alpha=0.7, color="#2c3e50")
    span = [min(actual.min(), predicted.min()), max(actual.max(), predicted.max())]
    top.plot(span, span, "--", color="#c0392b")
    top.set_xlabel("measured")
    top.set_ylabel("out-of-fold prediction")
    top.set_title(f"{target}\\n{models[target]}", fontsize=9)

    bottom = axes[1, column]
    bottom.scatter(predicted, predicted - actual, alpha=0.7, color="#16a085")
    bottom.axhline(0, color="#c0392b", ls="--")
    bottom.set_xlabel("prediction")
    bottom.set_ylabel("residual")

figure.tight_layout()
"""

_SHAP = """\
from src.evaluate.shap_analysis import shap_by_alloy_class, shap_values_for

for target, model_name in models.items():
    values, names, rows = shap_values_for(frame, target, model_name)
    importance = pd.Series(np.abs(values).mean(axis=0), index=names)
    print(f"{target} ({model_name}), top 5 by mean |SHAP|:")
    print(importance.nlargest(5).round(4).to_string())
    print()
"""

_SHAP_BY_CLASS = """\
breakdown = shap_by_alloy_class(frame, "joint_efficiency_uts", "LightGBM")
top = (breakdown.groupby("feature")["mean_abs_shap"].mean()
       .nlargest(6).index.tolist())
pivot = (breakdown[breakdown["feature"].isin(top)]
         .pivot(index="feature", columns="alloy_class", values="mean_abs_shap"))
rows_per_class = breakdown.groupby("alloy_class")["n_rows"].first()
print(rows_per_class.to_string())
pivot.round(4)
"""

CELLS = [
    ("md", _INTRO),
    ("md", _WHY_GROUPED_CV),
    ("code", _SETUP),
    ("md", _THE_FLOOR_IS_THE_TEST),
    ("code", _FLOOR),
    ("md", _HOW_TO_READ_THE_FLOOR),
    ("code", _FLOOR_FIGURE),
    ("md", _THREE_ROUTES_FOR_SIGMA_F),
    ("code", _FRACTURE_ROUTES),
    ("md", _THE_RATIO_IS_UNLEARNABLE),
    ("code", _RATIO_UNLEARNABLE),
    ("md", _WHAT_RESIDUALS_SHOW),
    ("code", _RESIDUALS),
    ("md", _SHAP_IS_IN_SAMPLE),
    ("code", _SHAP),
    ("md", _THE_E_GPA_CAVEAT),
    ("code", _SHAP_BY_CLASS),
    ("md", _NEGATIVE_RESULTS),
]
```

Define each markdown constant to its requirement:

| constant | requirement |
|---|---|
| `_WHY_GROUPED_CV` | That every score here is grouped by paper, and why a random K-fold split would be invalid on this corpus. |
| `_THE_FLOOR_IS_THE_TEST` | The mean-predictor floor as an inclusion test: a model that cannot beat predicting the training mean is not shipped, however plausible its R² looks alone. |
| `_HOW_TO_READ_THE_FLOOR` | How to read the figure, and that red bars are reported rather than hidden. |
| `_THREE_ROUTES_FOR_SIGMA_F` | **~150 words.** The three routes and what each measures, with the caveat stated explicitly: 0.708 uses measured UTS and is an upper bound, so it is not comparable to an end-to-end figure. |
| `_THE_RATIO_IS_UNLEARNABLE` | That the ratio itself is not learnable — every model below its own floor — which makes the median the best available estimator; and the concession, that a constant discards the real spread the histogram shows. |
| `_WHAT_RESIDUALS_SHOW` | What to look for: heteroscedasticity, and whether the extreme high-temperature rows sit in the tails. |
| `_SHAP_IS_IN_SAMPLE` | That these attributions are in-sample, and that they explain the *shipped* route's fitted target rather than a same-named direct model. |
| `_THE_E_GPA_CAVEAT` | The `E_GPa` caveat in full: looked up from alloy family and temperature-corrected, so its rank measures alloy identity rather than stiffness causing strength — and within one class it varies only with temperature, which is what makes the class-conditional view informative. |
| `_NEGATIVE_RESULTS` | The two negative results worth restating: `hollomon_n` and `hollomon_K` below floor, hence solved in closed form; and `elongation_pct` failing at n=167 on inconsistent gauge lengths. |

- [ ] **Step 2: Verify the two `src` helpers the cells call**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -c "
from src.models.scalar import cross_validate_target, evaluate_constant_ratio_route
import inspect
print(inspect.signature(cross_validate_target))
print(inspect.signature(evaluate_constant_ratio_route))
"
```
`_RESIDUALS` assumes `cross_validate_target` returns something with `actual` and `predicted`. If it returns a scores frame instead, find the function that exposes out-of-fold predictions (`grep -n 'out_of_fold\|predictions\|actual' src/models/scalar.py`) and use it. **Do not compute out-of-fold predictions by hand in the notebook** — that would duplicate pipeline logic, which the global constraints forbid. If no such helper exists, report it: adding one is a small `src/` change and belongs in this task, with a test.

- [ ] **Step 3: Build and execute**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m notebooks.build 03
```
This is the slow one. If it exceeds the 1800 s timeout, reduce the residual grid to two targets rather than raising the timeout, and say so in the markdown.

- [ ] **Step 4: Verify outputs and cross-check against the report**

Run the output-check snippet from Task 2 Step 3 against `notebooks/03_model_diagnostics.ipynb`. Then confirm three figures match `reports/final_report.md`: the constant-ratio R² prints **0.708**, the direct route **0.119**, and the ratio route **0.650**. Confirm the per-class row counts for `joint_efficiency_uts` are austenitic 80, dissimilar 49, aluminium 26, duplex 24, other 26.

- [ ] **Step 5: Commit**

```bash
git add notebooks/content/model_diagnostics.py notebooks/03_model_diagnostics.ipynb
git commit -m "docs: notebook 03, model diagnostics and the fracture-anchor evidence

Puts every target beside its own mean-predictor floor, so the negative results
are visible rather than absent, and shows the three fracture-strength routes with
the caveat that 0.708 is scored against measured UTS.

The post-UTS ratio histogram is the concession made explicit: a constant ratio
discards a real spread of sd 0.180, and it is discarded because no learner beats
the mean on it -- not because the variation is absent."
```

---

### Task 5: Notebook 04 — prediction demo

**Files:**
- Modify: `notebooks/content/prediction_demo.py`
- Create (generated): `notebooks/04_prediction_demo.ipynb`

**Interfaces:**
- Consumes: Task 1's harness.
- Produces: nothing later tasks import.

- [ ] **Step 1: Write the cells**

Replace `CELLS` in `notebooks/content/prediction_demo.py`:

```python
"""Cells for 04_prediction_demo.ipynb."""

_INTRO = """# 4. Prediction demo

The shipped predictor end to end: parameters in, anchors, refinement, curve out.
"""

_SETUP = """\
import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import pandas as pd

from src.models.predictor import CurvePredictor

predictor = CurvePredictor()
print(f"loaded from disk: {predictor.loaded_from_disk}")
print(f"fitted pipelines: {sorted(predictor.pipelines)}")
print(f"{len(predictor.alloy_families())} alloy families available")
"""

_CASES = """\
CASES = {
    "SS304, 2-pass, room temperature": dict(
        alloy_family="SS304", current_A=150, voltage_V=14,
        travel_speed_mm_min=150, gas_flow_L_min=12, thickness_mm=6, n_passes=2,
    ),
    "Al6061, single pass, low heat": dict(
        alloy_family="Al6061", current_A=100, voltage_V=12,
        travel_speed_mm_min=200, gas_flow_L_min=14, thickness_mm=4, n_passes=1,
    ),
    "duplex 2205, 3-pass": dict(
        alloy_family="duplex_2205", current_A=180, voltage_V=15,
        travel_speed_mm_min=120, gas_flow_L_min=14, thickness_mm=8, n_passes=3,
    ),
    "P92/SS304L dissimilar at 650 C": dict(
        alloy_family="P92_SS304L_dissimilar", current_A=160, voltage_V=14,
        travel_speed_mm_min=130, gas_flow_L_min=12, thickness_mm=8,
        n_passes=4, test_temp_C=650,
    ),
}

predictions = {name: predictor.predict(**kwargs) for name, kwargs in CASES.items()}
for name, prediction in predictions.items():
    print(f"{name}: {len(prediction.warnings)} warning(s), "
          f"refined={prediction.refinement is not None}")
"""

_SCALARS = """\
tables = []
for name, prediction in predictions.items():
    table = prediction.scalar_table().set_index("Property")["Value"].rename(name)
    tables.append(table)
pd.concat(tables, axis=1)
"""

_COUPLINGS = """\
from src.models.curve import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO

rows = []
for name, prediction in predictions.items():
    anchors = prediction.anchors
    rows.append({
        "case": name,
        "sigma_f / sigma_u": anchors.fracture_MPa / anchors.uts_MPa,
        "eps_u / eps_f": anchors.uniform_strain_pct / anchors.fracture_strain_pct,
        "sigma_f < sigma_u": anchors.fracture_MPa < anchors.uts_MPa,
        "eps_u < eps_f": anchors.uniform_strain_pct < anchors.fracture_strain_pct,
    })
print(f"expected ratios: {POST_UTS_DROP_RATIO} and {UNIFORM_TO_FRACTURE_STRAIN_RATIO}")
pd.DataFrame(rows).set_index("case").round(4)
"""

_CURVES = """\
figure, axes = plt.subplots(2, 2, figsize=(12, 8.5))
for axis, (name, prediction) in zip(axes.ravel(), predictions.items()):
    curve = prediction.curve
    anchors = prediction.anchors
    axis.plot(curve.strain_pct, curve.stress_MPa, "-", lw=2, color="#2c3e50")
    axis.plot([anchors.uniform_strain_pct], [anchors.uts_MPa], "o",
              color="#c0392b", ms=8, label="ultimate")
    axis.plot([anchors.fracture_strain_pct], [anchors.fracture_MPa], "s",
              color="#16a085", ms=8, label="fracture (derived)")
    axis.set_title(name, fontsize=9)
    axis.set_xlabel("strain (%)")
    axis.set_ylabel("stress (MPa)")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.25, lw=0.4)
figure.tight_layout()
"""

_REFINEMENT = """\
# Force an inconsistent anchor set so refinement has something to repair.
from src.models.curve import CurveAnchors
from src.models.nsga_refine import physics_violation, refine_anchors

inconsistent = CurveAnchors(
    E_GPa=200.0, yield_MPa=650.0, uts_MPa=600.0,
    uniform_strain_pct=8.0, fracture_MPa=600.0 * 0.84,
    fracture_strain_pct=8.0 / 0.811,
)
print(f"violation before: {physics_violation(inconsistent):.4f}")

result = refine_anchors(inconsistent)
print(f"violation after:  {physics_violation(result.anchors):.4f}")
print(f"pareto front size: {result.n_pareto}")
print(f"reason: {result.reason}")
print()
print("couplings survive refinement:")
print(f"  sigma_f / sigma_u = {result.anchors.fracture_MPa / result.anchors.uts_MPa:.4f}")
print(f"  eps_u / eps_f     = "
      f"{result.anchors.uniform_strain_pct / result.anchors.fracture_strain_pct:.4f}")
"""

CELLS = [
    ("md", _INTRO),
    ("md", _THIS_IS_THE_SHIPPED_PATH),
    ("code", _SETUP),
    ("md", _WHY_THESE_FOUR_CASES),
    ("code", _CASES),
    ("md", _PREDICTED_DERIVED_ANALYTIC),
    ("code", _SCALARS),
    ("md", _THE_COUPLINGS_ARE_STRUCTURAL),
    ("code", _COUPLINGS),
    ("md", _WHAT_THE_CURVES_SHOW),
    ("code", _CURVES),
    ("md", _WHY_A_HAND_BUILT_VIOLATION),
    ("code", _REFINEMENT),
    ("md", _USE_AND_MISUSE),
]
```

Define each markdown constant to its requirement:

| constant | requirement |
|---|---|
| `_THIS_IS_THE_SHIPPED_PATH` | That this is the shipped path — the same code the dashboard calls — loading persisted models rather than refitting. |
| `_WHY_THESE_FOUR_CASES` | Why these four, and that the dissimilar-at-650 °C case sits deliberately near the edge of the corpus so its warnings are visible. |
| `_PREDICTED_DERIVED_ANALYTIC` | Which of the eleven reported properties are predicted, which derived, and which analytic. |
| `_THE_COUPLINGS_ARE_STRUCTURAL` | That the two ratio columns must read exactly 0.84 and 0.811, and that this is a structural guarantee rather than a coincidence — which is why it is worth printing every time. |
| `_WHAT_THE_CURVES_SHOW` | That the elastic branch is analytic and the fracture point is derived, not predicted. |
| `_WHY_A_HAND_BUILT_VIOLATION` | Why the anchor set is constructed by hand: a real parameter set rarely triggers refinement now that both couplings are structural, so demonstrating the optimizer needs a σ_y > σ_u violation — one of the three checks that *can* still fail. |
| `_USE_AND_MISUSE` | ~130 words. What a user may and may not rely on this predictor for: trained on 35 papers, extrapolates poorly outside its parameter envelope, the elastic branch is analytic, and the post-UTS descent depth is a fixed ratio rather than a prediction. |

- [ ] **Step 2: Check `RefinementResult` field names**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -c "
from src.models.nsga_refine import RefinementResult
print([f for f in RefinementResult.__dataclass_fields__])
"
```
`_REFINEMENT` assumes `.anchors`, `.n_pareto` and `.reason`. Correct the cell to the real field names if they differ.

- [ ] **Step 3: Build, execute, verify**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m notebooks.build 04
```
Then run the output-check snippet from Task 2 Step 3 against `notebooks/04_prediction_demo.ipynb`, and confirm the coupling table reads 0.8400 and 0.8110 in every row — including after refinement. Anything else means a coupling is not holding, which is a real bug: report it rather than editing the prose.

- [ ] **Step 4: Commit**

```bash
git add notebooks/content/prediction_demo.py notebooks/04_prediction_demo.ipynb
git commit -m "docs: notebook 04, the shipped predictor end to end

Four parameter sets through the persisted models, with the coupling ratios
checked explicitly in a table -- including after NSGA-II refinement, which is
where they were previously discarded.

Refinement is demonstrated on a hand-built sigma_y > sigma_u violation, because
a real parameter set now rarely triggers the optimizer at all."
```

---

### Task 6: Bibliography module

**Files:**
- Create: `src/evaluate/bibliography.py`, `tests/evaluate/test_bibliography.py`, `data/references.csv` (header plus three real rows)

**Interfaces:**
- Consumes: `paper_group` from `src.models.scalar`.
- Produces:
  - `REFERENCES_PATH: str = "data/references.csv"`
  - `load_references(path: str = REFERENCES_PATH) -> pd.DataFrame`
  - `ieee_entry(row: pd.Series) -> str` — one formatted IEEE reference, no leading number.
  - `numbered_references(refs: pd.DataFrame) -> pd.DataFrame` — adds a `number` column, 1-based, ordered by first author surname then year, and returns a copy sorted by `number`.
  - `paper_key_numbers(refs: pd.DataFrame) -> dict[str, int]` — `paper_key` → citation number, for keys that have one.
  - `data_contributing_keys(frame: pd.DataFrame) -> set[str]` — the paper keys that contributed rows, from `paper_group`.
  - `references_chapter(refs: pd.DataFrame) -> str` — the full markdown for `reports/thesis/07-references.md`.

**CSV schema** — exactly these columns, in this order:

`paper_key,authors,title,venue,year,volume,issue,pages,doi,is_data_source`

`paper_key` is empty for background-only works that contributed no rows. `is_data_source` is `true`/`false`. `volume`, `issue` and `pages` may be empty.

- [ ] **Step 1: Write the failing test**

Create `tests/evaluate/test_bibliography.py`:

```python
"""The bibliography's contract.

Numbering must be deterministic: the thesis chapters cite [n], so a reordering
between builds would silently repoint every citation in the document.
"""

import pandas as pd
import pytest

from src.evaluate.bibliography import (
    ieee_entry,
    load_references,
    numbered_references,
    paper_key_numbers,
    references_chapter,
)


def _row(**overrides):
    base = {
        "paper_key": "saha2025",
        "authors": "A. Saha and B. Roy",
        "title": "Pulsed TIG welding of SS304H",
        "venue": "Materials Today",
        "year": 2025,
        "volume": "12",
        "issue": "3",
        "pages": "45-58",
        "doi": "10.1016/j.matt.2025.01.001",
        "is_data_source": True,
    }
    base.update(overrides)
    return pd.Series(base)


class TestIeeeEntry:
    def test_formats_a_complete_journal_reference(self):
        assert ieee_entry(_row()) == (
            'A. Saha and B. Roy, "Pulsed TIG welding of SS304H," '
            "Materials Today, vol. 12, no. 3, pp. 45-58, 2025, "
            "doi: 10.1016/j.matt.2025.01.001."
        )

    def test_omits_volume_issue_and_pages_when_absent(self):
        entry = ieee_entry(_row(volume="", issue="", pages=""))
        assert "vol." not in entry and "no." not in entry and "pp." not in entry
        assert entry.endswith("doi: 10.1016/j.matt.2025.01.001.")

    def test_omits_the_doi_when_absent(self):
        entry = ieee_entry(_row(doi=""))
        assert "doi:" not in entry
        assert entry.endswith("2025.")

    def test_keeps_the_title_in_quotes(self):
        assert '"Pulsed TIG welding of SS304H,"' in ieee_entry(_row())


class TestNumbering:
    @staticmethod
    def _frame():
        return pd.DataFrame([
            _row(paper_key="zhang2020", authors="C. Zhang", year=2020),
            _row(paper_key="alpha2019", authors="A. Alpha", year=2019),
            _row(paper_key="alpha2021", authors="A. Alpha", year=2021),
        ])

    def test_numbers_from_one_with_no_gaps(self):
        numbered = numbered_references(self._frame())
        assert numbered["number"].tolist() == [1, 2, 3]

    def test_orders_by_surname_then_year(self):
        numbered = numbered_references(self._frame())
        assert numbered["paper_key"].tolist() == ["alpha2019", "alpha2021", "zhang2020"]

    def test_is_stable_against_input_order(self):
        """Chapters cite [n]; a reorder between builds would repoint every citation."""
        forward = numbered_references(self._frame())
        backward = numbered_references(self._frame().iloc[::-1].reset_index(drop=True))
        assert forward["paper_key"].tolist() == backward["paper_key"].tolist()

    def test_maps_paper_keys_to_their_numbers(self):
        mapping = paper_key_numbers(numbered_references(self._frame()))
        assert mapping == {"alpha2019": 1, "alpha2021": 2, "zhang2020": 3}

    def test_background_only_works_are_numbered_but_unmapped(self):
        frame = pd.DataFrame([
            _row(paper_key="alpha2019", authors="A. Alpha", year=2019),
            _row(paper_key="", authors="B. Background", year=2018,
                 is_data_source=False),
        ])
        numbered = numbered_references(frame)
        assert len(numbered) == 2
        assert set(paper_key_numbers(numbered)) == {"alpha2019"}


class TestAgainstTheRealCorpus:
    @pytest.fixture(scope="class")
    def refs(self):
        return load_references()

    def test_the_csv_loads_with_the_declared_columns(self, refs):
        assert list(refs.columns) == [
            "paper_key", "authors", "title", "venue", "year",
            "volume", "issue", "pages", "doi", "is_data_source",
        ]

    def test_every_entry_has_the_mandatory_fields(self, refs):
        for _, row in refs.iterrows():
            for field in ["authors", "title", "venue", "year"]:
                assert str(row[field]).strip(), f"{row['paper_key']}: empty {field}"

    def test_paper_keys_are_unique(self, refs):
        keyed = refs[refs["paper_key"].astype(str).str.strip() != ""]
        assert not keyed["paper_key"].duplicated().any()

    def test_every_data_source_has_a_paper_key(self, refs):
        sources = refs[refs["is_data_source"]]
        assert (sources["paper_key"].astype(str).str.strip() != "").all()


class TestReferencesChapter:
    def test_renders_numbered_entries_in_order(self):
        frame = pd.DataFrame([
            _row(paper_key="alpha2019", authors="A. Alpha", year=2019),
            _row(paper_key="zhang2020", authors="C. Zhang", year=2020),
        ])
        chapter = references_chapter(numbered_references(frame))
        assert chapter.index("[1] A. Alpha") < chapter.index("[2] C. Zhang")

    def test_includes_the_paper_key_mapping_table(self):
        """`dak2025b` in the data must be traceable to its citation number."""
        frame = pd.DataFrame([_row(paper_key="alpha2019", authors="A. Alpha")])
        chapter = references_chapter(numbered_references(frame))
        assert "alpha2019" in chapter
        assert "| paper_key |" in chapter
```

- [ ] **Step 2: Run test to verify it fails**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/evaluate/test_bibliography.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.evaluate.bibliography'`

- [ ] **Step 3: Create the CSV with three real rows**

Create `data/references.csv`. Fill the three rows below by reading the matching PDFs in `research_paper/` — do not invent metadata. Task 7 adds the rest.

```csv
paper_key,authors,title,venue,year,volume,issue,pages,doi,is_data_source
```

Add rows for `saha2025`, `dak2025b` and `generoso2023` — the three largest data contributors (50, 6 and 24 rows). Find each PDF by searching for the alloy and year, and read its first page for authors, title, venue and DOI.

- [ ] **Step 4: Write the module**

Create `src/evaluate/bibliography.py`:

```python
"""IEEE-numbered bibliography, and the map from paper_key to citation number.

The citation data is a curated CSV rather than extracted text. Front matter across
47 publisher layouts does not parse reliably, and a bibliography that is 90 percent
right is worse than one entered by hand: a wrong DOI is undetectable by eye and
propagates into every citation of that work.

Numbering is derived, not stored, and ordered by first-author surname then year, so
it is stable against the CSV's row order. The thesis cites [n]; if numbering shifted
between builds every citation in the document would silently repoint.
"""

from __future__ import annotations

import os

import pandas as pd

from src.models.scalar import paper_group

REFERENCES_PATH = "data/references.csv"

COLUMNS = [
    "paper_key", "authors", "title", "venue", "year",
    "volume", "issue", "pages", "doi", "is_data_source",
]


def load_references(path: str = REFERENCES_PATH) -> pd.DataFrame:
    """The curated citation table, with empty optional fields as empty strings."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    frame = frame[COLUMNS].copy()
    frame["year"] = frame["year"].astype(int)
    frame["is_data_source"] = (
        frame["is_data_source"].str.strip().str.lower().isin({"true", "1", "yes"})
    )
    return frame


def _surname(authors: str) -> str:
    """Sort key: the first author's surname, lowercased.

    IEEE gives initials before surname ("A. Saha"), so the surname is the last token
    of the first author, not the first.
    """
    first = str(authors).split(" and ")[0].strip()
    return first.split()[-1].lower() if first else ""


def ieee_entry(row: pd.Series) -> str:
    """One IEEE reference, without its bracketed number."""
    parts = [f'{row["authors"]}, "{row["title"]}," {row["venue"]}']

    if str(row.get("volume", "")).strip():
        parts.append(f'vol. {row["volume"]}')
    if str(row.get("issue", "")).strip():
        parts.append(f'no. {row["issue"]}')
    if str(row.get("pages", "")).strip():
        parts.append(f'pp. {row["pages"]}')
    parts.append(str(row["year"]))

    entry = ", ".join(parts)
    doi = str(row.get("doi", "")).strip()
    return f"{entry}, doi: {doi}." if doi else f"{entry}."


def numbered_references(refs: pd.DataFrame) -> pd.DataFrame:
    """Add a stable 1-based ``number``, ordered by first-author surname then year."""
    ordered = (
        refs.assign(_surname=refs["authors"].map(_surname))
        .sort_values(["_surname", "year", "title"], kind="stable")
        .drop(columns="_surname")
        .reset_index(drop=True)
    )
    ordered.insert(0, "number", range(1, len(ordered) + 1))
    return ordered


def paper_key_numbers(refs: pd.DataFrame) -> dict[str, int]:
    """``paper_key`` -> citation number, skipping background-only works."""
    keyed = refs[refs["paper_key"].astype(str).str.strip() != ""]
    return dict(zip(keyed["paper_key"], keyed["number"].astype(int)))


def data_contributing_keys(frame: pd.DataFrame) -> set[str]:
    """The paper keys that actually contributed specimen rows."""
    return set(paper_group(frame).dropna().unique())


def references_chapter(refs: pd.DataFrame) -> str:
    """Markdown for the thesis references chapter, plus the traceability table."""
    lines = [
        "# References",
        "",
        "Numbered in IEEE style, ordered by first-author surname then year.",
        "",
    ]
    for _, row in refs.iterrows():
        lines.append(f'[{int(row["number"])}] {ieee_entry(row)}')
        lines.append("")

    lines += [
        "## Data-source traceability",
        "",
        "Every `paper_id` in the dataset reduces to a `paper_key` (its prefix), and "
        "each key maps to the reference below. A trailing `b` distinguishes a second "
        "work by the same author and year; the first is not necessarily in the corpus.",
        "",
        "| paper_key | reference | rows contributed |",
        "|---|---|---|",
    ]
    return "\n".join(lines) + "\n"


def write_references_chapter(
    output_path: str = "reports/thesis/07-references.md",
    references_path: str = REFERENCES_PATH,
) -> str:
    """Generate the references chapter from the curated CSV."""
    refs = numbered_references(load_references(references_path))
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(references_chapter(refs))
    return output_path
```

- [ ] **Step 4b: Fill in the traceability table rows**

`references_chapter` currently emits the table header with no rows. Complete it: for each `paper_key` in `paper_key_numbers`, emit a row with the key, `[n]`, and the row count. The row count needs the modeling table, so give `references_chapter` an optional second parameter:

```python
def references_chapter(
    refs: pd.DataFrame, row_counts: dict[str, int] | None = None
) -> str:
```

and after the header emit, for each key sorted by number:

```python
    for key, number in sorted(paper_key_numbers(refs).items(), key=lambda kv: kv[1]):
        count = (row_counts or {}).get(key, "")
        lines.append(f"| `{key}` | [{number}] | {count} |")
```

`write_references_chapter` computes `row_counts` as `paper_group(build_modeling_table(output_path=None)).value_counts().to_dict()`. Add a test asserting a key with a known count renders that count.

- [ ] **Step 5: Run the tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/evaluate/test_bibliography.py -v`
Expected: PASS. `TestAgainstTheRealCorpus` passes on the three-row CSV — it checks field completeness, not coverage. Coverage is Task 7.

- [ ] **Step 6: Commit**

```bash
git add src/evaluate/bibliography.py tests/evaluate/test_bibliography.py data/references.csv
git commit -m "feat: IEEE bibliography with deterministic numbering

Citation data is a curated CSV, not extracted text: front matter across 47
publisher layouts does not parse reliably, and a bibliography that is 90 percent
right is worse than one entered by hand, because a wrong DOI is undetectable by
eye and propagates into every citation of that work.

Numbering is derived from author surname and year rather than stored, so it is
stable against the CSV's row order -- the chapters cite [n], and a reorder
between builds would silently repoint every citation in the thesis."
```

---

### Task 7: Populate the bibliography from the PDFs

**Files:**
- Modify: `data/references.csv`, `tests/evaluate/test_bibliography.py`
- Create (generated): `reports/thesis/07-references.md`

**Interfaces:**
- Consumes: everything from Task 6.
- Produces: a complete `data/references.csv` and the generated references chapter that Plan B's chapters cite.

**This is reading work, not coding work.** 35 data-contributing papers must each get a citation. Read each PDF's first page and transcribe; do not guess a DOI or a volume.

- [ ] **Step 1: Add the coverage test first**

Append to `tests/evaluate/test_bibliography.py`, and add `data_contributing_keys` to that file's existing import block from `src.evaluate.bibliography` — Task 6 deliberately left it out, because an import with no user yet is dead code:

```python
class TestCoverage:
    """Every paper that contributed a row must be citable.

    Without this, a paper could contribute 50 rows to the results and appear nowhere
    in the bibliography -- which in a thesis is a citation failure, not a typo.
    """

    @pytest.fixture(scope="class")
    def corpus(self):
        from src.features.targets import build_modeling_table

        return build_modeling_table(output_path=None)

    @pytest.fixture(scope="class")
    def refs(self):
        return load_references()

    def test_every_data_contributing_paper_is_cited(self, refs, corpus):
        cited = set(refs["paper_key"].astype(str).str.strip()) - {""}
        contributing = data_contributing_keys(corpus)
        assert not (contributing - cited), sorted(contributing - cited)

    def test_no_paper_key_is_cited_that_contributed_nothing(self, refs, corpus):
        """A key with no rows means a typo in the CSV or a stale entry."""
        cited = set(refs["paper_key"].astype(str).str.strip()) - {""}
        assert not (cited - data_contributing_keys(corpus)), sorted(
            cited - data_contributing_keys(corpus)
        )

    def test_every_data_source_carries_a_doi(self, refs):
        sources = refs[refs["is_data_source"]]
        missing = sources[sources["doi"].str.strip() == ""]["paper_key"].tolist()
        assert not missing, f"data sources without a DOI: {missing}"
```

- [ ] **Step 2: Run it to see the gap**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/evaluate/test_bibliography.py::TestCoverage -v`
Expected: FAIL, listing the 32 uncited keys. That list is your worklist.

- [ ] **Step 3: Map PDFs to paper keys**

The filenames are opaque (`1-s2.0-S026412752400649X-main.pdf`), so build the mapping by reading. The 35 keys are:

```
alzahrani2025  casanueva2023  cheng2025      dak2022        dak2025b
dewangan2024   fei2019        generoso2023   ghosh2026      guo2025
han2024        jamrozik2021   ji2023         kanan2026      kumar2023
mahajan2021    mani2021       minh2024       moradi2025     narayanan2025
nascimento2011 pan2022        pan2023b       rhode2024      saha2025
sakai2015      sauraw2021     shridhar2025   singh2013      takahashi2024
tolvanen2024   vinothkumar2018 wan2024       yelamasetti2024 yelamasetti2024b
```

Each key is `<first-author-surname><year>` with an optional `b` for a second work by the same author and year. Use `data/raw_extracted_specimens.csv`'s alloy and temperature columns for the paper you are trying to place — a key like `dak2025b_p92_304l_650c` tells you to look for a P92/SS304L dissimilar paper by Dak from 2025.

Read each PDF's first page with the Read tool and record: authors (IEEE initials-then-surname form, `and` between the last two), title, venue, year, volume, issue, pages, DOI.

`research_paper/split/` holds `part_*.pdf` files — these are page ranges of a larger document, not separate works. Check whether any is the only copy of a needed paper before ignoring the directory.

- [ ] **Step 4: Fill the CSV**

Add one row per key. Quote any field containing a comma. Set `is_data_source` to `true` for all 35.

Then add background-only works with an empty `paper_key` and `is_data_source=false`, for the strands the lit review needs that no dataset row came from: constitutive models (Ramberg-Osgood, Hollomon), functional data analysis and fPCA, NSGA-II, SHAP, and figure-digitization practice. Aim for the total to land near 40 references, per the agreed ~12-page literature review.

- [ ] **Step 5: Run the coverage tests**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests/evaluate/test_bibliography.py -v`
Expected: PASS. If `test_no_paper_key_is_cited_that_contributed_nothing` fails, you have a typo in a `paper_key` — fix the CSV, not the test.

- [ ] **Step 6: Generate the references chapter**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -c "
from src.evaluate.bibliography import write_references_chapter
print(write_references_chapter())
"
```
Read `reports/thesis/07-references.md`. Confirm the numbering runs 1..N with no gaps, the traceability table lists all 35 keys with row counts summing to 227, and the `b`-suffix note is present.

- [ ] **Step 7: Full suite and commit**

Run: `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q`

```bash
git add data/references.csv tests/evaluate/test_bibliography.py reports/thesis/07-references.md
git commit -m "docs: cite all 35 data-contributing papers, plus background works

A test now asserts the bibliography covers every paper_key that contributed a
row, and that no cited key contributed nothing -- a paper supplying 50 of 227
rows while appearing nowhere in the references is a citation failure, not a typo,
and it is exactly the kind of gap nobody notices by reading.

The traceability table maps each paper_key to its reference number and row count,
so a figure in the results can be traced back to the paper it came from."
```

---

## Verification

Done when all of the following hold:

1. `PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q` is green.
2. `python -m notebooks.build` regenerates all four notebooks with no errors, and `git status` shows only expected churn.
3. All four `notebooks/0*.ipynb` are committed with outputs, and no code cell has an `error` output.
4. Notebook 01 prints 227 rows / 35 papers / 43 curves; notebook 02 prints a median apparent-modulus ratio of ≈0.11 across 43 curves from 13 papers — the 43/13 population, not the 34/9 subset that `reports/final_report.md` mixed up (see Task 8); notebook 03 prints 0.708 / 0.119 / 0.650 for the three σ_f routes; notebook 04's coupling table reads 0.8400 and 0.8110 in every row including post-refinement.
5. `data/references.csv` covers all 35 data-contributing paper keys, every data source has a DOI or is on the allowlist with a stated reason, and no cited key contributed zero rows.
6. `reports/thesis/07-references.md` numbers 1..N with no gaps, and its traceability table's row counts sum to 227.
7. `reports/final_report.md`'s repair-condition/maraging, elastic-modulus and hollomon_K claims (Task 8) are computed rather than typed, and match the numbers `src/evaluate/final_report.py` actually produces.

---

### Task 8: Three false claims in the shipped report, and one dormant gap

Not part of the original scope. Notebooks 01–04 exist to be read critically, and doing
that surfaced three sentences in `reports/final_report.md` whose numbers do not match
what the code computes. Each was found by an implementer checking a figure against its
source rather than assuming it, and each was independently verified by the controller
before being scheduled here. A fourth, related issue was found by inspection rather
than by a wrong number: a function that feeds this report has a gap that happens not
to be triggered by the current data.

This task fixes the report generator, never the generated `.md` — that is the project's
central rule, and hand-editing the output would just make the next regeneration
silently revert the fix.

**Files:**
- Modify: `src/evaluate/final_report.py`, `src/curves/descriptors.py`, `src/models/scalar.py`
- Test: `tests/evaluate/test_final_report.py` (create if absent — check first), `tests/models/test_scalar.py`

**Interfaces:**
- Consumes: `evaluate_absolute_target`, `paper_group` from `src.models.scalar`; the
  existing `_usable_rows_and_groups` helper Task 4 of the 2026-08-05 plan extracted in
  `src/models/scalar.py` (shared by `cross_validate_target` and
  `out_of_fold_predictions`).
- Produces: no new public interface. `evaluate_absolute_target` gains the same
  non-positive-row exclusion for `LOG_TARGETS` that the sibling functions already have.

- [ ] **Step 1: Repair-condition and maraging paper counts**

`src/evaluate/final_report.py`'s limitations section states:

```
Repair-condition (R0/R1/R2) and maraging-steel coverage rests on 3 and 1 papers,
```

Measured directly from the modeling table: rows with a `repair_condition` other than
`"none"` come from **2** papers (`nascimento2011`, `sakai2015`), not 3; rows with
`alloy_family == "maraging_18Ni300"` come from **2** papers (`sakai2015`,
`takahashi2024`), not 1; and there is no `R0` in the data at all —
`repair_condition` takes only `{"none", "R1", "R2"}`.

Replace the hardcoded sentence with one computed from the frame, inside
`generate_report`:

```python
repaired = frame[frame["repair_condition"].notna() & (frame["repair_condition"] != "none")]
maraging = frame[frame["alloy_family"] == "maraging_18Ni300"]
repair_conditions = sorted(repaired["repair_condition"].unique())
```

and in the limitations f-string:

```python
- **Repair-condition ({'/'.join(repair_conditions)}) and maraging-steel coverage is
  thin**: {len(repaired)} rows from {paper_group(repaired).nunique()} papers, and
  {len(maraging)} rows from {paper_group(maraging).nunique()} papers respectively —
  one paper (`sakai2015`) supplies both. Conclusions on these slices carry wide
  uncertainty.
```

Write a test in `tests/evaluate/test_final_report.py` asserting the rendered limitations
text contains the paper counts actually present in a real modeling table, not a fixed
string — e.g. build the frame, compute the same two counts independently, and assert
both appear in the generated markdown.

- [ ] **Step 2: The elastic-modulus population mismatch**

The same section states:

```
Across 34 curves from nine papers the apparent modulus is a median of 0.11x the
handbook value (max 0.82), because these papers plot crosshead displacement.
```

Measured: `apparent_E_ratio` is present on **all 43** curves from **13** papers —
median 0.1070, max 0.8202. The "34 curves from nine papers" figure is a *different*
population, filtered additionally on `reported_yield_MPa` being present; that
subset's own max is 0.5284, not 0.82. The sentence combines a count from one filter
with a max from another, and a reader takes all four numbers as describing one set.

Fix: state it over the population the max and median actually both come from — all
43 curves, 13 papers. The `reported_yield_MPa` filter is irrelevant to a claim about
modulus and should be dropped, not reconciled.

```python
with_ratio = descriptors[descriptors["apparent_E_ratio"].notna()]
ratio = with_ratio["apparent_E_ratio"]
ratio_papers = with_ratio["paper_id"].str.replace(r"_.*", "", regex=True).nunique()
```

```python
- **The source figures' elastic regions are unusable.** Across {len(with_ratio)}
  curves from {ratio_papers} papers the apparent modulus is a median of
  {ratio.median():.2f}x the handbook value (max {ratio.max():.2f}), because these
  papers plot crosshead displacement. ...
```

Test: assert the rendered count, paper count, median and max are internally consistent
— i.e. recompute all four from the single filtered population the test constructs, and
assert the markdown contains each, so a future change that reintroduces a second
filter would show up as a assertion failure rather than a silent drift.

- [ ] **Step 3: The stale docstring in `descriptors.py`**

`src/curves/descriptors.py` module docstring says "a median of 0.12 times the handbook
value". Measured value is 0.107. Update the docstring to state the source of the
number rather than a hardcoded figure that will drift again — e.g. "see
`reports/final_report.md`'s limitations section for the current measured ratio" or
recompute it in a doctest-style comment if the module already has one. Do not simply
retype `0.107`; that is the same failure mode one level down.

- [ ] **Step 4: The `hollomon_K` floor claim**

The "what did not work" section states:

```
`hollomon_n` (best real model R² ...) and `hollomon_K` (R² ...) are not predictable
from these features — both fall below the mean-predictor floor.
```

Measured: `hollomon_n` best R² is −0.414 against a −0.073 floor (genuinely below).
`hollomon_K` best R² is −0.052 against a **−0.057** floor — it *beats* its floor by
0.005. Both are still negative and unusable, so the conclusion (solve both in closed
form) is right; the stated reason for `hollomon_K` is wrong.

Fix the wording to state what is actually true — neither is usable, but for different
reasons:

```python
- `hollomon_n` (best real model R² {n_r2:.3f} against a {n_floor:.3f} floor) is not
  predictable from these features. `hollomon_K` (R² {k_r2:.3f} against a
  {k_floor:.3f} floor) technically clears its own floor, but both scores are still
  negative — neither model explains more variance than a constant would, and K's
  margin over its floor is well inside the noise band at n=43. Both are solved in
  closed form from the predicted anchor points instead, which also guarantees the
  fitted law passes exactly through them.
```

Also check the neighboring `elongation_pct` sentence ("fails despite 167 rows") against
its own floor — measured R² −0.071 against a −0.120 floor, so it also *beats* its floor
while remaining unusable. If the existing wording already avoids claiming it falls
below its floor, leave it; if it makes the same claim `hollomon_K` made, fix it the
same way.

Test: assert the rendered sentence's `beats_floor` claims match
`best.loc[best.target == 'hollomon_K', 'r2'] > floor.loc[floor.target == 'hollomon_K', 'mean_predictor_r2']`
computed independently in the test, for both `hollomon_n` and `hollomon_K`.

- [ ] **Step 5: Close the dormant `LOG_TARGETS` gap in `evaluate_absolute_target`**

`out_of_fold_predictions` and `cross_validate_target` both exclude non-positive rows
for `LOG_TARGETS` members before deriving groups and folds, via the shared
`_usable_rows_and_groups` helper. `evaluate_absolute_target` — which feeds
`reports/scalar_model_comparison.csv` and the Stage-1 table — does not: it derives its
own `direct_rows`/`ratio_rows`/`common` intersection independently and has no
non-positive filter.

Measured: currently **zero** rows are non-positive across every `LOG_TARGETS` member
in the modeling table, so today's published numbers are unaffected. This is a latent
correctness gap, not a live wrong number — fix it defensively rather than because a
current figure is wrong.

`evaluate_absolute_target`'s row-selection shape genuinely differs from the other two
functions (it intersects a direct set with an indirect set rather than filtering one
column), so do not force it through `_usable_rows_and_groups` verbatim. Add the same
non-positive exclusion inline, applied to `direct_rows` before the intersection:

```python
    direct_rows = frame[frame[target].notna()]
    if target in LOG_TARGETS:
        direct_rows = direct_rows[direct_rows[target] > 0]
    ratio_rows = frame[frame[ratio_target].notna() & frame[scale_column].notna()]
    common = direct_rows.index.intersection(ratio_rows.index)
```

Test in `tests/models/test_scalar.py`: construct a synthetic frame where a
`LOG_TARGETS` member has one non-positive row, and assert `evaluate_absolute_target`
excludes it from both `n` and the fitted rows — mirroring the test shape Task 4 of the
2026-08-05 plan used to catch the same gap in `out_of_fold_predictions`.

- [ ] **Step 6: Regenerate and verify**

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m pytest tests -q
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m src.evaluate.final_report
```

Read the four changed passages in the regenerated `reports/final_report.md`. Confirm:
repair/maraging counts read 2 and 2 with no `R0`; the elastic-modulus sentence reads
43 curves / 13 papers with a max matching that population; `hollomon_K`'s sentence no
longer claims it falls below its floor; `elongation_pct`'s sentence is checked and
fixed if it has the same problem.

Then re-run notebook 02, since it independently computes the 43/13 population and
should already agree — this is a cross-check, not a source of new numbers:

```bash
PYTHONPATH=. /c/btp-venv/Scripts/python.exe -m notebooks.build 02
```

- [ ] **Step 7: Commit**

```bash
git add src/evaluate/final_report.py src/curves/descriptors.py src/models/scalar.py \
        tests/evaluate/test_final_report.py tests/models/test_scalar.py \
        reports/final_report.md
git commit -m "fix: three report claims contradicted their own tables

repair-condition and maraging paper counts said 3 and 1; measured are 2 and 2,
and the data has no R0 at all. The elastic-modulus sentence quoted a count and
paper count from one filter and a max from a different, larger population --
34/nine-papers/median 0.11 alongside a max of 0.82 that actually belongs to all
43 curves. hollomon_K was said to fall below its mean-predictor floor; it clears
it by 0.005, though both are still negative and unusable.

All three found by implementers on this branch checking a figure against its
source rather than assuming it, and all three are now computed rather than
typed, so they cannot drift out of step with the tables above them again.

Also closes a dormant gap: evaluate_absolute_target lacked the non-positive-row
exclusion for LOG_TARGETS that its two sibling functions already have. Currently
untriggered -- zero non-positive rows exist today -- fixed defensively rather
than because a published number is wrong."
```

## Notes for the implementer

- **Notebooks must not re-implement pipeline logic.** If a notebook needs something `src/` does not expose, the fix is a small tested addition to `src/`, not a copy in a cell. Task 4 Step 2 is the likely place this bites.
- **Do not raise `EXECUTE_TIMEOUT_S` to make a slow notebook pass.** Reduce what that notebook computes and say so in its markdown.
- **Do not invent citation metadata.** A plausible-looking wrong DOI is worse than a missing one, because nothing will catch it. If a PDF's front matter is genuinely unreadable, leave the field empty, note it, and let `test_every_data_source_carries_a_doi` fail loudly — then report it.
- The `b` suffix on `dak2025b`, `pan2023b` and `yelamasetti2024b` means a second work by that author and year. The first is not necessarily in the corpus, and the references chapter says so — do not invent an `a` entry to make the set look complete.

## Out of scope

The thesis chapters themselves (00–06), which are Plan B and depend on this plan's `paper_key` → number mapping. Converting the thesis to DOCX or PDF. The seven follow-ups parked at the end of the 2026-08-05 plan.
