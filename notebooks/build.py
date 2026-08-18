"""Assemble and execute the exploratory notebooks from plain Python cell lists.

Generated rather than hand-authored on purpose. These notebooks quote counts, scores
and figures measured from the dataset and the trained models, and a hand-authored
notebook has no way to notice when those move -- it just keeps displaying last year's
numbers. Regenerating is one command, so the same rule the report follows applies
here: nothing is typed in that could be computed.

Usage:
    python -m notebooks.build             # build and execute every notebook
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
