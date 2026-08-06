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
import re

import pandas as pd

from src.features.targets import build_modeling_table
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


_FIRST_AUTHOR_BREAK = re.compile(r",| and ")


def _surname(authors: str) -> str:
    """Sort key: the first author's surname, lowercased.

    IEEE gives initials before surname ("A. Saha"), so the surname is the last
    whitespace token of the first author, not the first. That token must come
    from the first author in isolation, cut at whichever delimiter appears
    *first* -- a comma or " and " -- not at the sole " and ". With three or
    more authors the CSV joins them in Oxford form ("A, B, C, ..., and Z"), so
    cutting on " and " alone keeps everything up to that one join point: every
    author except the last, plus the join's own trailing comma. The surname
    extracted is then whoever sits second-to-last, not the first author, and a
    stray comma rides along into the sort key besides. Cutting at the first
    comma-or-" and " instead isolates exactly the first author regardless of
    how many follow.

    A first-author particle surname (e.g. "A. R. G. de Azevedo") still keys on
    the final token ("azevedo") rather than "de azevedo" -- a known, accepted
    limitation, not handled here.
    """
    first = _FIRST_AUTHOR_BREAK.split(str(authors).strip(), maxsplit=1)[0].strip()
    return first.split()[-1].strip(",.;:").lower() if first else ""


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


# Task 7 found no local PDF in research_paper/ for these six data-contributing
# keys, despite an exhaustive search of every file in that directory. Each was
# instead verified against its Crossref registration record (title, full author
# list, DOI) and corroborated against the dataset's own source_paper citation
# and alloy/process subject match. That is a real, weaker form of verification
# than reading a paper's own front matter, so it is surfaced in the generated
# chapter rather than left to live only in a report outside the thesis. This
# set is intentionally a hardcoded literal, not a CSV column: adding a
# provenance column would be a schema change touching Task 6's contract, and
# six known exceptions do not warrant it. If a PDF for one of these surfaces
# later, remove its key here once the row has been re-verified against it.
CROSSREF_VERIFIED_ONLY = frozenset({
    "ghosh2026", "guo2025", "moradi2025", "narayanan2025", "sauraw2021",
    "yelamasetti2024b",
})

"""Marker appended to a Crossref-only entry's own number, so the distinction is
visible at the entry rather than only in a footnote after the last one. An examiner
reading [10] must not have to reach entry [43] to learn it was verified differently."""
CROSSREF_MARKER = "†"  # dagger


def references_chapter(
    refs: pd.DataFrame, row_counts: dict[str, int] | None = None
) -> str:
    """Markdown for the thesis references chapter, plus the traceability table."""
    lines = [
        "# References",
        "",
        "Numbered in IEEE style, ordered by first-author surname then year.",
        "",
    ]
    for _, row in refs.iterrows():
        marker = (
            CROSSREF_MARKER
            if str(row["paper_key"]).strip() in CROSSREF_VERIFIED_ONLY
            else ""
        )
        lines.append(f'[{int(row["number"])}]{marker} {ieee_entry(row)}')
        lines.append("")

    crossref_only = [
        (key, number)
        for key, number in sorted(
            paper_key_numbers(refs).items(), key=lambda kv: kv[1]
        )
        if key in CROSSREF_VERIFIED_ONLY
    ]
    if crossref_only:
        cited = ", ".join(
            f"`{key}` [{number}]{CROSSREF_MARKER}" for key, number in crossref_only
        )
        # A blockquote, and stating what was actually checked: as ordinary prose
        # between the reference list and the traceability table it read as a
        # paragraph of the document rather than as a note about it, and it never
        # said what "verified against Crossref" covered -- that scope lived only in
        # this module's docstring, which no thesis reader sees.
        lines += [
            f"> **{CROSSREF_MARKER} Verification note.** No copy of record was "
            "available locally for these data sources. Each was verified instead "
            "against its Crossref registration record — title, full author list "
            "and DOI — and corroborated against the dataset's own source citation "
            "and its alloy/process subject match. That is a weaker form of "
            "verification than reading a paper's own front matter, so it is "
            f"disclosed here rather than left implicit: {cited}.",
            "",
        ]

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
    for key, number in sorted(paper_key_numbers(refs).items(), key=lambda kv: kv[1]):
        count = (row_counts or {}).get(key, "")
        lines.append(f"| `{key}` | [{number}] | {count} |")
    return "\n".join(lines) + "\n"


def write_references_chapter(
    output_path: str = "reports/thesis/07-references.md",
    references_path: str = REFERENCES_PATH,
) -> str:
    """Generate the references chapter from the curated CSV."""
    refs = numbered_references(load_references(references_path))
    row_counts = paper_group(
        build_modeling_table(output_path=None)
    ).value_counts().to_dict()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(references_chapter(refs, row_counts))
    return output_path
