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
    def test_registers_the_five_promised_notebooks(self):
        assert set(NOTEBOOKS) == {
            "01_dataset_exploration",
            "02_curve_conditioning",
            "03_model_diagnostics",
            "04_prediction_demo",
            "05_inverse_design",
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
