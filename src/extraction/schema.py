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


class PostWeldCondition(str, Enum):
    """Heat-treatment state of the joint or its parent metal.

    Distinct from ``RepairCondition``: several papers hold welding parameters
    fixed and vary only the heat treatment, so without this field those
    specimens are indistinguishable in feature space.
    """

    AS_WELDED = "as_welded"
    PWHT = "pwht"
    CRYOTREATED = "cryotreated"
    BASE_RECRYSTALLIZED = "base_recrystallized"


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
    post_weld_condition: PostWeldCondition = PostWeldCondition.AS_WELDED
    # Test temperature, not welding temperature. Ten of the digitized curves are
    # elevated-temperature tests spanning 250-850 C.
    test_temp_C: float = 25.0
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
