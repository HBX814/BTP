"""The bibliography's contract.

Numbering must be deterministic: the thesis chapters cite [n], so a reordering
between builds would silently repoint every citation in the document.
"""

import re

import pandas as pd
import pytest

from src.evaluate.bibliography import (
    CROSSREF_MARKER,
    CROSSREF_VERIFIED_ONLY,
    _surname,
    data_contributing_keys,
    ieee_entry,
    load_references,
    numbered_references,
    paper_key_numbers,
    references_chapter,
)

THESIS_CHAPTER_PATH = "reports/thesis/07-references.md"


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


class TestSurnameExtraction:
    """The sort key is the *first* author's surname.

    The bug this guards against took the text before the sole ``" and "`` --
    every author except the last -- once the CSV used the Oxford ``", and "``
    form. Isolating the first author *before* extracting a surname (split on
    whichever comes first, a comma or ``" and "``) is what makes 1-, 2- and
    3+-author strings all key correctly; a first-author particle surname (e.g.
    "A. R. G. de Azevedo") is a known, accepted exception -- see
    TestNumbering's real-corpus test.
    """

    @pytest.mark.parametrize(
        "authors, expected",
        [
            ("A. Saha", "saha"),
            ("A. Saha and B. Roy", "saha"),
            ("A. Saha, B. Roy and C. Das", "saha"),
            (
                "G. Dak, K. Guguloth, S. Sirohi, M. S. Adin, and C. Pandey",
                "dak",
            ),
            ("", ""),
        ],
    )
    def test_extracts_the_first_authors_surname(self, authors, expected):
        assert _surname(authors) == expected


class TestNumbering:
    @staticmethod
    def _frame():
        return pd.DataFrame([
            _row(paper_key="zhang2020", authors="C. Zhang", year=2020),
            _row(paper_key="alpha2019", authors="A. Alpha", year=2019),
            _row(paper_key="alpha2021", authors="A. Alpha", year=2021),
        ])

    @staticmethod
    def _multiauthor_frame():
        """Three real, 3+-author, Oxford-comma citation strings.

        The old ``_surname`` took the author before the sole ``" and "``, so
        every one of these rows keyed on the wrong author; only a frame like
        this one would have caught it -- the module's other fixtures are all
        1- or 2-author and passed throughout the bug's lifetime.
        """
        return pd.DataFrame([
            _row(paper_key="saha2025", year=2025, authors=(
                "S. Saha, B. Haldar, H. Joardar, S. Das, S. Mondal, and "
                "S. Tadepalli"
            )),
            _row(paper_key="dak2025b", year=2025, authors=(
                "G. Dak, K. Guguloth, S. Sirohi, M. S. Adin, and C. Pandey"
            )),
            _row(paper_key="generoso2023", year=2023, authors=(
                "V. M. A. Generoso, L. M. de Souza, E. C. Pereira, "
                "S. N. Monteiro, and A. R. G. de Azevedo"
            )),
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

    def test_orders_multiauthor_rows_by_first_author_surname(self):
        """Dak < Generoso < Saha alphabetically; none of these keys are 1- or
        2-author, so this is the case the old ``_surname`` got wrong.
        """
        numbered = numbered_references(self._multiauthor_frame())
        assert numbered["paper_key"].tolist() == [
            "dak2025b", "generoso2023", "saha2025",
        ]

    def test_is_stable_against_input_order_with_multiauthor_rows(self):
        """The 1-/2-author stability test above would have passed throughout
        this bug's lifetime; only a multi-author fixture exercises it.
        """
        forward = numbered_references(self._multiauthor_frame())
        backward = numbered_references(
            self._multiauthor_frame().iloc[::-1].reset_index(drop=True)
        )
        assert forward["paper_key"].tolist() == backward["paper_key"].tolist()

    @staticmethod
    def _surname_year_tie_frame():
        """Two rows sharing both surname and year, differing only in title.

        This is the real corpus's one genuine tie: `yelamasetti2024` and
        `yelamasetti2024b` share a first author and a year, so only the third
        sort key -- `"title"` -- decides which gets the lower number. The
        existing stability tests all use distinct surnames, and the test pinning
        the real corpus's numbers covers three keys none of which would move if
        `"title"` were dropped, so nothing until now exercised the tie-break at
        all: removing that key would silently swap two committed citation
        numbers and the suite would stay green.
        """
        return pd.DataFrame([
            _row(paper_key="yelamasetti2024b", year=2024,
                 authors="V. Yelamasetti and T. Vardhan",
                 title="Optimization of TIG parameters for dissimilar joints"),
            _row(paper_key="yelamasetti2024", year=2024,
                 authors="V. Yelamasetti and T. Vardhan",
                 title="Mechanical properties of dissimilar TIG welds"),
        ])

    def test_breaks_a_surname_and_year_tie_on_title(self):
        numbered = numbered_references(self._surname_year_tie_frame())
        # "Mechanical..." < "Optimization..." so the plain key precedes the `b`.
        assert numbered["paper_key"].tolist() == [
            "yelamasetti2024", "yelamasetti2024b",
        ]
        assert numbered["number"].tolist() == [1, 2]

    def test_a_surname_and_year_tie_is_stable_against_input_order(self):
        """Without the title key this passes by input order alone on one
        ordering and fails on the other; with it, both agree."""
        forward = numbered_references(self._surname_year_tie_frame())
        backward = numbered_references(
            self._surname_year_tie_frame().iloc[::-1].reset_index(drop=True)
        )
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

    def test_numbers_the_committed_rows_by_correct_first_author_surname(self, refs):
        """Pins the artifact the thesis actually consumes: these three rows all
        have 3+ authors in Oxford-comma form, which is exactly what the numbering
        bug got wrong. Task 6 fixed these numbers when the CSV held only these
        three rows (1, 2, 3); Task 7 populated the other 40 references, so their
        absolute numbers shifted -- 5, 9 and 33 reflect where Dak, Generoso and
        Saha now fall among the full, alphabetically-ordered corpus, not a
        regression of the surname-extraction fix this test guards.
        """
        mapping = paper_key_numbers(numbered_references(refs))
        assert mapping["dak2025b"] < mapping["generoso2023"] < mapping["saha2025"]
        assert (mapping["dak2025b"], mapping["generoso2023"], mapping["saha2025"]) == (
            5, 9, 33,
        )

    def test_the_corpus_has_exactly_one_surname_and_year_tie(self, refs):
        """`yelamasetti2024`/`yelamasetti2024b` are the only pair the third sort
        key decides. If a CSV edit ever adds another, the tie-break unit test
        above is the thing that has to keep covering it.
        """
        numbered = numbered_references(refs)
        keyed = numbered.assign(surname=numbered["authors"].map(_surname))
        tied = keyed.groupby(["surname", "year"]).filter(lambda g: len(g) > 1)
        assert sorted(tied["paper_key"]) == ["yelamasetti2024", "yelamasetti2024b"]

    def test_the_one_real_tie_is_ordered_by_title(self, refs):
        """Both share surname and year, so `"title"` alone puts them at 42 and 43
        in that order. Dropping that sort key would swap two committed citation
        numbers with nothing else in the suite noticing.
        """
        mapping = paper_key_numbers(numbered_references(refs))
        assert mapping["yelamasetti2024"] < mapping["yelamasetti2024b"]

        titles = refs.set_index("paper_key")["title"]
        assert titles["yelamasetti2024"] < titles["yelamasetti2024b"]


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

    def test_flags_crossref_only_verified_keys_in_a_footnote(self):
        """A key with no local PDF was verified against Crossref instead; that
        weaker form of verification must be visible in the chapter itself, not
        only in a report outside the thesis.
        """
        key = next(iter(CROSSREF_VERIFIED_ONLY))
        frame = pd.DataFrame([
            _row(paper_key="alpha2019", authors="A. Alpha", year=2019),
            _row(paper_key=key, authors="Z. Zzz", year=2020),
        ])
        chapter = references_chapter(numbered_references(frame))
        assert f"`{key}`" in chapter
        assert "Crossref" in chapter

        # The note has to say what was checked, not just that something was:
        # "verified against Crossref" is not a scope a reader can evaluate.
        assert "title" in chapter and "author list" in chapter and "DOI" in chapter
        assert "Verification note" in chapter

    def test_marks_the_crossref_only_entrys_own_number(self):
        """A reader reaching an affected entry must see the distinction there,
        not only in a note printed after the last entry in the list.
        """
        key = next(iter(CROSSREF_VERIFIED_ONLY))
        frame = pd.DataFrame([
            _row(paper_key="alpha2019", authors="A. Alpha", year=2019),
            _row(paper_key=key, authors="Z. Zzz", year=2020),
        ])
        chapter = references_chapter(numbered_references(frame))
        assert f"[2]{CROSSREF_MARKER} Z. Zzz" in chapter
        # The unaffected entry must stay unmarked.
        assert "[1] A. Alpha" in chapter
        assert f"[1]{CROSSREF_MARKER}" not in chapter

    def test_does_not_render_a_crossref_footnote_when_no_such_key_is_present(self):
        frame = pd.DataFrame([_row(paper_key="alpha2019", authors="A. Alpha")])
        chapter = references_chapter(numbered_references(frame))
        assert "Crossref" not in chapter
        assert CROSSREF_MARKER not in chapter


class TestTheCommittedChapterIsNotStale:
    """`reports/thesis/07-references.md` is a generated artifact, and until now
    nothing asserted it matched its generator. An edit to `data/references.csv`
    without regenerating would ship a chapter whose `[n]` no longer matched the
    CSV -- and every citation in the thesis body points at those numbers -- with
    the suite green throughout.

    Renders and compares rather than calling `write_references_chapter`, so the
    test never writes into the tracked tree.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def rendered(cls):
        from src.features.targets import build_modeling_table
        from src.models.scalar import paper_group

        row_counts = paper_group(
            build_modeling_table(output_path=None)
        ).value_counts().to_dict()
        return references_chapter(numbered_references(load_references()), row_counts)

    def test_the_committed_chapter_equals_a_fresh_render(self, rendered):
        with open(THESIS_CHAPTER_PATH, encoding="utf-8") as handle:
            committed = handle.read()

        committed_lines = committed.splitlines()
        fresh_lines = rendered.splitlines()
        first_difference = next(
            (
                index
                for index, (a, b) in enumerate(zip(committed_lines, fresh_lines))
                if a != b
            ),
            None,
        )
        assert first_difference is None, (
            f"{THESIS_CHAPTER_PATH} line {first_difference + 1} is stale:\n"
            f"  committed: {committed_lines[first_difference]!r}\n"
            f"  fresh:     {fresh_lines[first_difference]!r}\n"
            "Regenerate with "
            "`python -c \"from src.evaluate.bibliography import "
            "write_references_chapter; write_references_chapter()\"`."
        )
        assert len(committed_lines) == len(fresh_lines), (
            f"{THESIS_CHAPTER_PATH} has {len(committed_lines)} lines, a fresh "
            f"render has {len(fresh_lines)}."
        )

    def test_every_crossref_only_key_is_marked_beside_its_own_number(self, rendered):
        """The six affected entries in the real chapter, not a two-row fixture."""
        mapping = paper_key_numbers(numbered_references(load_references()))
        for key in sorted(CROSSREF_VERIFIED_ONLY):
            number = mapping[key]
            assert f"[{number}]{CROSSREF_MARKER} " in rendered, (
                f"{key} is Crossref-only but [{number}] carries no marker"
            )

    def test_no_other_entry_carries_the_marker(self, rendered):
        marked = set(re.findall(rf"^\[(\d+)\]{CROSSREF_MARKER} ", rendered, re.M))
        mapping = paper_key_numbers(numbered_references(load_references()))
        expected = {str(mapping[key]) for key in CROSSREF_VERIFIED_ONLY}
        assert marked == expected


class TestCoverage:
    """Every paper that contributed a row must be citable.

    Without this, a paper could contribute 50 rows to the results and appear nowhere
    in the bibliography -- which in a thesis is a citation failure, not a typo.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def corpus(cls):
        from src.features.targets import build_modeling_table

        return build_modeling_table(output_path=None)

    @pytest.fixture(scope="class")
    @classmethod
    def refs(cls):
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
        # These two have no DOI to give: singh2013 is a WASET paper that prints none
        # (confirmed: no doi.org link anywhere on its page), and sakai2015 is a PhD
        # thesis, which has no DOI by nature. Any OTHER data source missing one is a
        # real gap this test still has to catch.
        KNOWN_DOI_LESS = frozenset({"singh2013", "sakai2015"})
        sources = refs[refs["is_data_source"]]
        missing = set(
            sources[sources["doi"].str.strip() == ""]["paper_key"]
        ) - KNOWN_DOI_LESS
        assert not missing, f"data sources without a DOI: {sorted(missing)}"
