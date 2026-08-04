"""Test temperature and post-weld condition per specimen.

Neither field was captured during the original extraction, yet both are
first-order drivers of the measured response:

* ``test_temp_C`` -- ten of the digitized curves are elevated-temperature tests.
  Without this feature the model sees near-identical welding parameters mapped to
  ultimate strengths differing by more than a factor of ten (``dak2025b`` ranges
  from 630 MPa at 25 C to 50 MPa at 850 C) with nothing to explain the spread.

* ``post_weld_condition`` -- several papers vary heat treatment as their study
  variable while holding welding parameters fixed. ``dak2022`` contributes four
  curves that form as-welded / PWHT pairs; without this feature those pairs are
  indistinguishable in feature space and the model cannot fit both.

Every value below was read from the source PDF rather than inferred from the
specimen identifier, because the identifiers are ambiguous. Three cases in
particular do not mean what their suffix suggests:

* ``mani2021`` UT/HT/CT are untreated / heat-treated / **cryotreated** post-weld
  conditions, all tested at room temperature -- not test temperatures.
* ``rhode2024`` CR/HT are the **base metal's** cold-rolled and
  recrystallized-at-1020C conditions, again both tested at room temperature.
* ``yelamasetti2024`` RT/HT *are* test temperatures, and the paper states them
  explicitly as 27 C and 350 C.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

ROOM_TEMPERATURE_C = 25.0

AS_WELDED = "as_welded"
PWHT = "pwht"
CRYOTREATED = "cryotreated"
BASE_RECRYSTALLIZED = "base_recrystallized"

VALID_CONDITIONS = {AS_WELDED, PWHT, CRYOTREATED, BASE_RECRYSTALLIZED}

# Verified from the source PDFs. Keys are exact paper_id values.
VERIFIED: dict[str, Tuple[float, str]] = {
    # Mani et al. 2021, Materials 14(6):1560 -- "the tensile properties of heat
    # treated (HT), cryotreated (CT), and untreated (UT) specimens were studied".
    # Post-weld conditions; all room temperature.
    "mani2021_monel400_ss316l_ut": (ROOM_TEMPERATURE_C, AS_WELDED),
    "mani2021_monel400_ss316l_ht": (ROOM_TEMPERATURE_C, PWHT),
    "mani2021_monel400_ss316l_ct": (ROOM_TEMPERATURE_C, CRYOTREATED),
    # Rhode et al. 2024, Welding in the World 68:1563-1573 -- "two material
    # conditions of the HEA were considered: (1) the initial cold-rolled (CR)
    # condition and an (2) additional recrystallization via heat treatment (HT)
    # of the CR-condition at 1020 C for 1 h". Base-metal conditions, room temp.
    "rhode2024_hea_ss304_cr": (ROOM_TEMPERATURE_C, AS_WELDED),
    "rhode2024_hea_ss304_ht": (ROOM_TEMPERATURE_C, BASE_RECRYSTALLIZED),
    # Yelamasetti et al. 2024, High Temp. Mater. Process. 43:20240003 -- "tensile
    # properties of both TIG weldments are evaluated at room temperature (27 C)
    # and elevated temperature (350 C)".
    "yelamasetti2024_sdss_ss316l_cc_rt": (27.0, AS_WELDED),
    "yelamasetti2024_sdss_ss316l_pc_rt": (27.0, AS_WELDED),
    "yelamasetti2024_sdss_ss316l_cc_ht": (350.0, AS_WELDED),
    "yelamasetti2024_sdss_ss316l_pc_ht": (350.0, AS_WELDED),
}

# Suffixes naming an explicit test temperature in degrees Celsius.
_TEMPERATURE_SUFFIX = re.compile(r"_(\d+)c$", re.IGNORECASE)
_ROOM_TEMPERATURE_SUFFIX = re.compile(r"_rt$", re.IGNORECASE)

# Suffixes naming a post-weld condition.
_CONDITION_SUFFIXES = (
    ("_pwht", PWHT),
    ("_aw", AS_WELDED),
)


def resolve_test_temperature(paper_id: str) -> Tuple[float, bool]:
    """Return ``(temperature_C, is_assumed)`` for a specimen.

    A verified entry or an explicit numeric suffix gives ``is_assumed=False``.
    Everything else falls back to room temperature and is flagged, because most
    TIG tensile studies test at room temperature but do not always say so.
    """
    if paper_id in VERIFIED:
        return VERIFIED[paper_id][0], False

    match = _TEMPERATURE_SUFFIX.search(paper_id)
    if match:
        return float(match.group(1)), False

    if _ROOM_TEMPERATURE_SUFFIX.search(paper_id):
        return ROOM_TEMPERATURE_C, False

    return ROOM_TEMPERATURE_C, True


def resolve_post_weld_condition(paper_id: str) -> Tuple[str, bool]:
    """Return ``(condition, is_assumed)`` for a specimen."""
    if paper_id in VERIFIED:
        return VERIFIED[paper_id][1], False

    lowered = paper_id.lower()
    for suffix, condition in _CONDITION_SUFFIXES:
        if lowered.endswith(suffix):
            return condition, False

    return AS_WELDED, True


def resolve(paper_id: str) -> Tuple[float, str, list[str]]:
    """Return ``(test_temp_C, post_weld_condition, assumed_field_names)``."""
    temperature, temperature_assumed = resolve_test_temperature(paper_id)
    condition, condition_assumed = resolve_post_weld_condition(paper_id)

    assumed = []
    if temperature_assumed:
        assumed.append("test_temp_C")
    if condition_assumed:
        assumed.append("post_weld_condition")

    return temperature, condition, assumed
