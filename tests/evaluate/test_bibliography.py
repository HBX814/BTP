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
    # classmethod, not an instance method: pytest deprecates instance-method
    # fixtures at class scope and the warning would leave test output non-pristine.
    @pytest.fixture(scope="class")
    @classmethod
    def refs(cls):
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

    def test_a_key_with_a_known_row_count_renders_that_count(self):
        """The traceability table's third column comes from row_counts, not the CSV."""
        frame = pd.DataFrame([_row(paper_key="alpha2019", authors="A. Alpha")])
        chapter = references_chapter(
            numbered_references(frame), row_counts={"alpha2019": 50}
        )
        assert "| `alpha2019` | [1] | 50 |" in chapter
