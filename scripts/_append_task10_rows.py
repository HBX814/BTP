"""One-off script (Task 10): append literature-extracted specimen rows to
data/raw_extracted_specimens.csv. Not part of the pipeline; safe to delete
after the CSV is committed.
"""
import csv

COLS = [
    "paper_id", "alloy_family", "base_alloy", "tig_variant", "current_A",
    "voltage_V", "travel_speed_mm_min", "gas_flow_L_min", "electrode",
    "filler", "thickness_mm", "bevel_angle_deg", "root_gap_mm", "n_passes",
    "haz_width_mm", "repair_condition", "E_GPa", "poisson_ratio",
    "density_kg_m3", "yield_MPa", "uts_MPa", "elongation_pct",
    "fracture_strain_pct", "hardness_HV", "has_curve", "curve_file",
    "source_paper",
]

rows = []


def add(paper_id, source_paper, **kw):
    r = {c: "" for c in COLS}
    r["paper_id"] = paper_id
    r["source_paper"] = source_paper
    r["repair_condition"] = kw.pop("repair_condition", "none")
    r["has_curve"] = kw.pop("has_curve", "false")
    r["curve_file"] = kw.pop("curve_file", "")
    # heat_input_kJ_mm is a Specimen field, but Task 5's raw CSV has no such
    # column (build_dataset.py computes it from V/I/speed when possible) --
    # drop it here rather than adding a column outside the fixed schema.
    kw.pop("heat_input_kJ_mm", None)
    for k, v in kw.items():
        assert k in COLS, f"unknown column {k}"
        r[k] = "" if v is None else v
    rows.append(r)


NASCIMENTO = "Nascimento et al. 2011, J. Mater. Process. Technol. 211:1126-1135"
add("nascimento2011_4130_or", NASCIMENTO, alloy_family="AISI_4130", base_alloy="AISI 4130",
    tig_variant="standard", current_A=40, voltage_V=12, travel_speed_mm_min=180,
    gas_flow_L_min=5, thickness_mm=0.89, n_passes=1, haz_width_mm=3.01,
    yield_MPa=671, uts_MPa=778, elongation_pct=3.81)
add("nascimento2011_4130_1r", NASCIMENTO, alloy_family="AISI_4130", base_alloy="AISI 4130",
    tig_variant="standard", thickness_mm=0.89, n_passes=2, haz_width_mm=4.72,
    repair_condition="R1")
add("nascimento2011_4130_2r", NASCIMENTO, alloy_family="AISI_4130", base_alloy="AISI 4130",
    tig_variant="standard", thickness_mm=0.89, n_passes=3, haz_width_mm=5.02,
    repair_condition="R2")

DAK2022 = "Dak & Pandey 2022, J. Manuf. Process. 80:829-851"
add("dak2022_p92_304l_vgroove_aw", DAK2022, alloy_family="P92_SS304L_dissimilar",
    base_alloy="P92/AISI 304L dissimilar", tig_variant="standard", thickness_mm=10,
    bevel_angle_deg=37.5, root_gap_mm=1.5, n_passes=4, haz_width_mm=3.96,
    heat_input_kJ_mm=3.158, yield_MPa=291, uts_MPa=660, elongation_pct=35.89)
add("dak2022_p92_304l_vgroove_pwht", DAK2022, alloy_family="P92_SS304L_dissimilar",
    base_alloy="P92/AISI 304L dissimilar", tig_variant="standard", thickness_mm=10,
    bevel_angle_deg=37.5, root_gap_mm=1.5, n_passes=4, haz_width_mm=3.96,
    heat_input_kJ_mm=3.158, yield_MPa=301, uts_MPa=643, elongation_pct=36.96)
add("dak2022_p92_304l_narrowgroove_aw", DAK2022, alloy_family="P92_SS304L_dissimilar",
    base_alloy="P92/AISI 304L dissimilar", tig_variant="standard", thickness_mm=10,
    bevel_angle_deg=37.5, root_gap_mm=1.5, n_passes=4, haz_width_mm=3.29,
    heat_input_kJ_mm=2.754, yield_MPa=266, uts_MPa=640, elongation_pct=43.08)
add("dak2022_p92_304l_narrowgroove_pwht", DAK2022, alloy_family="P92_SS304L_dissimilar",
    base_alloy="P92/AISI 304L dissimilar", tig_variant="standard", thickness_mm=10,
    bevel_angle_deg=37.5, root_gap_mm=1.5, n_passes=4, haz_width_mm=3.29,
    heat_input_kJ_mm=2.754, yield_MPa=237, uts_MPa=609, elongation_pct=32.80)

MAHAJAN = "Mahajan et al. 2021, Mater. Today Proc. 56:3073-3077"
for pid, filler, uts in [
    ("mahajan2021_304_er308l", "ER308L", 602),
    ("mahajan2021_304_er316l", "ER316L", 580),
    ("mahajan2021_304_er310", "ER310", 503),
]:
    add(pid, MAHAJAN, alloy_family="SS304", base_alloy="SS304", tig_variant="standard",
        filler=filler, current_A=170, thickness_mm=6, bevel_angle_deg=60,
        root_gap_mm=2.4, n_passes=2, uts_MPa=uts)

JI2023 = "Ji et al. 2023, J. Mater. Res. Technol. 27:5965-5976"
add("ji2023_6061t6_fullweld", JI2023, alloy_family="Al6061", base_alloy="6061-T6",
    tig_variant="standard", filler="ER6061", current_A=240, voltage_V=20,
    travel_speed_mm_min=660, thickness_mm=3, uts_MPa=115, elongation_pct=6.44)
add("ji2023_6061t6_singlepass", JI2023, alloy_family="Al6061", base_alloy="6061-T6",
    tig_variant="standard", filler="ER6061", current_A=240, voltage_V=20,
    travel_speed_mm_min=660, thickness_mm=3, n_passes=1, uts_MPa=77.32, elongation_pct=3.66)

VINOTHKUMAR = "Vinoth Kumar & Balasubramanian 2018, Data in Brief 18:102-110"
for pid, uts, el in [
    ("vinothkumar2018_304hcu_rt", 570, 39.2),
    ("vinothkumar2018_304hcu_550c", 444, 38.6),
    ("vinothkumar2018_304hcu_600c", 425, 35.1),
    ("vinothkumar2018_304hcu_650c", 395, 39.4),
]:
    add(pid, VINOTHKUMAR, alloy_family="Super304HCu", base_alloy="Super 304HCu",
        tig_variant="pulsed", voltage_V=11, travel_speed_mm_min=70, thickness_mm=3.5,
        uts_MPa=uts, elongation_pct=el)

KANAN = "Kanan 2026, Reports in Mech. Eng. 7(1):215-225"
for pid, current, speed, uts in [
    ("kanan2026_316l_90A_100mm", 90, 100, 550),
    ("kanan2026_316l_130A_100mm", 130, 100, 610),
    ("kanan2026_316l_90A_150mm", 90, 150, 530),
    ("kanan2026_316l_130A_150mm", 130, 150, 590),
    ("kanan2026_316l_90A_200mm", 90, 200, 510),
    ("kanan2026_316l_130A_200mm", 130, 200, 570),
]:
    add(pid, KANAN, alloy_family="SS316", base_alloy="AISI 316L", tig_variant="standard",
        filler="ER316L", current_A=current, travel_speed_mm_min=speed, thickness_mm=5,
        uts_MPa=uts)

PAN2022 = "Pan et al. 2022, Metals 12(7):1157"
for pid, current, yield_, uts in [
    ("pan2022_6061_100a_1", 100, 82.6, 210.7),
    ("pan2022_6061_100a_2", 100, 91.9, 215.2),
    ("pan2022_6061_170a_1", 170, 97.9, 226.7),
    ("pan2022_6061_170a_2", 170, 94.6, 216.5),
    ("pan2022_6061_220a_1", 220, 100.9, 218.4),
    ("pan2022_6061_220a_2", 220, 98.6, 215.9),
]:
    add(pid, PAN2022, alloy_family="Al6061", base_alloy="6061-T6", tig_variant="standard",
        filler="ER4043", voltage_V=20, travel_speed_mm_min=180, thickness_mm=2,
        n_passes=2, current_A=current, yield_MPa=yield_, uts_MPa=uts)

SINGH2013 = "Singh et al. 2013, WASET IJMISE 7(11):795-798"
for pid, current, gas, speed, uts in [
    ("singh2013_5083_A", 210, 7, 89, 115),
    ("singh2013_5083_B", 210, 6.5, 102, 107),
    ("singh2013_5083_C", 210, 6, 98, 103),
    ("singh2013_5083_D", 225, 6.5, 98, 115),
    ("singh2013_5083_E", 225, 6, 89, 105),
    ("singh2013_5083_F", 225, 7, 102, 127),
    ("singh2013_5083_G", 240, 6, 102, 109),
    ("singh2013_5083_H", 240, 7, 98, 129),
    ("singh2013_5083_I", 240, 6.5, 89, 118),
]:
    add(pid, SINGH2013, alloy_family="Al5083", base_alloy="5083", tig_variant="standard",
        filler="ER5356", thickness_mm=5, bevel_angle_deg=60,
        current_A=current, gas_flow_L_min=gas, travel_speed_mm_min=speed, uts_MPa=uts)

MANI2021 = "Mani et al. 2021, Materials 14(6):1560"
for pid, yield_, uts, el in [
    ("mani2021_monel400_ss316l_ut", 186.06, 548.06, 24.81),
    ("mani2021_monel400_ss316l_ht", 238.87, 574.26, 29.65),
    ("mani2021_monel400_ss316l_ct", 263.43, 659.11, 34.37),
]:
    add(pid, MANI2021, alloy_family="Monel400_SS316L_dissimilar",
        base_alloy="Monel 400 / SS316L dissimilar", tig_variant="standard",
        filler="ERNiCrFe-5", current_A=120, voltage_V=14, travel_speed_mm_min=210,
        gas_flow_L_min=16, thickness_mm=3, bevel_angle_deg=30, root_gap_mm=2,
        yield_MPa=yield_, uts_MPa=uts, elongation_pct=el)

YELAMASETTI = "Yelamasetti et al. 2024, High Temp. Mater. Process. 43:20240003"
for pid, variant, current, yield_, uts, el in [
    ("yelamasetti2024_sdss_ss316l_cc_rt", "standard", 140, 258, 600, 26),
    ("yelamasetti2024_sdss_ss316l_pc_rt", "pulsed", None, 360, 695, 29),
    ("yelamasetti2024_sdss_ss316l_cc_ht", "standard", 140, 231, 456, 20),
    ("yelamasetti2024_sdss_ss316l_pc_ht", "pulsed", None, 253, 475, 21),
]:
    add(pid, YELAMASETTI, alloy_family="SDSS2507_SS316L_dissimilar",
        base_alloy="SDSS2507/AISI316L dissimilar", tig_variant=variant, filler="ER2205",
        thickness_mm=6, bevel_angle_deg=30, n_passes=2, current_A=current,
        yield_MPa=yield_, uts_MPa=uts, elongation_pct=el)

SHRIDHAR = "Shridhar et al. 2025, Sci. Rep. 15:27052"
add("shridhar2025_304_1018_gtaw_aw", SHRIDHAR, alloy_family="SS304_AISI1018_dissimilar",
    base_alloy="AISI304/AISI1018 dissimilar", tig_variant="standard", filler="ER309L",
    thickness_mm=8, bevel_angle_deg=30, n_passes=3, yield_MPa=438, uts_MPa=605)
add("shridhar2025_304_1018_gtaw_pwht", SHRIDHAR, alloy_family="SS304_AISI1018_dissimilar",
    base_alloy="AISI304/AISI1018 dissimilar", tig_variant="standard", filler="ER309L",
    thickness_mm=8, bevel_angle_deg=30, n_passes=3, yield_MPa=425, uts_MPa=574)

DEWANGAN = "Dewangan et al. 2024, Mater. Des. Process. Commun. 2024:3444959"
add("dewangan2024_ti6al4v_platea", DEWANGAN, alloy_family="Ti6Al4V", base_alloy="Ti-6Al-4V",
    tig_variant="standard", filler="Ti-6Al-4V wire", electrode="tungsten 2mm",
    thickness_mm=3, voltage_V=24, current_A=190, yield_MPa=350, uts_MPa=420)
add("dewangan2024_ti6al4v_plateb", DEWANGAN, alloy_family="Ti6Al4V", base_alloy="Ti-6Al-4V",
    tig_variant="standard", filler="Ti-6Al-4V wire", electrode="tungsten 2mm",
    thickness_mm=3, voltage_V=20, current_A=230, yield_MPa=370, uts_MPa=430)

# --- Batch 3 ---

SAHA_TABLE = [
    # run, gas_flow, filler(0/1), passes, flux(0/1), root_gap, heat_input_kJmm, uts, elong
    (1, 10, 0, 1, 0, 0, 0.768, 284.32, 3.96), (2, 14, 0, 1, 0, 0, 0.768, 274.86, 3.61),
    (3, 10, 0, 1, 0, 0, 0.768, 212.62, 1.62), (4, 14, 0, 1, 0, 0, 0.768, 218.67, 1.76),
    (5, 10, 0, 1, 0, 0, 1.119, 349.40, 4.95), (6, 14, 0, 1, 0, 0, 1.119, 334.96, 4.58),
    (7, 10, 0, 1, 0, 0, 1.119, 424.50, 17.696), (8, 14, 0, 1, 0, 0, 1.119, 346.06, 5.28),
    (9, 10, 0, 1, 0, 0, 0.943, 206.29, 9.232), (10, 14, 0, 1, 0, 0, 0.943, 370.22, 13.00),
    (11, 12, 0, 1, 0, 0, 0.943, 231.54, 2.26), (12, 12, 0, 1, 0, 0, 0.943, 351.62, 4.33),
    (13, 12, 0, 1, 0, 0, 0.768, 328.31, 3.71), (14, 12, 0, 1, 0, 0, 1.119, 332.86, 3.77),
    (15, 12, 0, 1, 0, 0, 0.943, 352.36, 4.00), (16, 12, 0, 1, 0, 0, 0.943, 331.42, 3.76),
    (17, 12, 0, 1, 0, 0, 0.943, 339.82, 4.17), (18, 12, 0, 1, 0, 0, 0.943, 311.691, 6.781),
    (19, 12, 0, 1, 0, 0, 0.943, 326.61, 4.00), (20, 12, 0, 1, 0, 0, 0.943, 331.42, 4.05),
    (21, 10, 0, 2, 0, 0, 1.18, 481.73, 23.368), (22, 14, 0, 2, 0, 0, 1.18, 434.276, 12.673),
    (23, 10, 0, 2, 0, 0, 1.18, 476.82, 17.562), (24, 14, 0, 2, 0, 0, 1.18, 416.834, 11.643),
    (25, 12, 0, 2, 0, 0, 0.964, 422.754, 12.843),
    (26, 10, 0, 2, 1, 0, 1.264, 648.64, 26.884), (27, 14, 0, 2, 1, 0, 1.264, 628.94, 26.224),
    (28, 10, 0, 2, 1, 0, 1.264, 656.86, 28.342), (29, 14, 0, 2, 1, 0, 1.264, 636.41, 26.482),
    (30, 12, 0, 2, 1, 0, 1.01, 602.083, 30.887),
    (31, 10, 1, 2, 0, 1.2, 1.337, 361.34, 11.342), (32, 14, 1, 2, 0, 1.2, 1.337, 468.69, 16.546),
    (33, 10, 1, 2, 0, 2.0, 1.337, 622.243, 22.643), (34, 14, 1, 2, 0, 2.0, 1.337, 642.536, 26.892),
    (35, 10, 1, 2, 0, 1.2, 1.52, 656.172, 31.342), (36, 14, 1, 2, 0, 1.2, 1.52, 634.562, 26.472),
    (37, 10, 1, 2, 0, 2.0, 1.52, 664.239, 31.573), (38, 14, 1, 2, 0, 2.0, 1.52, 676.126, 34.003),
    (39, 10, 1, 2, 0, 1.6, 1.458, 616.362, 24.346), (40, 14, 1, 2, 0, 1.6, 1.458, 621.643, 24.63),
    (41, 12, 1, 2, 0, 1.2, 1.458, 416.631, 16.583), (42, 12, 1, 2, 0, 2.0, 1.458, 616.263, 23.064),
    (43, 12, 1, 2, 0, 1.6, 1.337, 618.472, 24.664), (44, 12, 1, 2, 0, 1.6, 1.52, 671.473, 29.376),
    (45, 12, 1, 2, 0, 1.6, 1.458, 334.682, 6.642), (46, 12, 1, 2, 0, 1.6, 1.458, 346.732, 8.772),
    (47, 12, 1, 2, 0, 1.6, 1.458, 364.862, 12.568), (48, 12, 1, 2, 0, 1.6, 1.458, 628.02, 26.568),
    (49, 12, 1, 2, 0, 1.6, 1.458, 386.793, 14.782), (50, 12, 1, 2, 0, 1.6, 1.458, 621.462, 23.843),
]
SAHA = "Saha et al. 2025, Crystals 15:529"
for run, gas, filler_flag, passes, flux, root_gap, hi, uts, el in SAHA_TABLE:
    variant = "a_tig" if flux == 1 else ("standard" if filler_flag == 1 else "autogenous")
    add(f"saha2025_ss304h_run{run:02d}", SAHA, alloy_family="SS304H", base_alloy="SS304H",
        tig_variant=variant, thickness_mm=8, travel_speed_mm_min=73.2,
        gas_flow_L_min=gas, n_passes=passes, root_gap_mm=root_gap,
        heat_input_kJ_mm=hi, uts_MPa=uts, elongation_pct=el,
        filler=("SS304H filler wire 1.2mm" if filler_flag == 1 else None))

ALZAHRANI = "Alzahrani et al. 2025, J. Manuf. Mater. Process. 9(1):21"
for pid, filler, yield_, uts, el in [
    ("alzahrani2025_6082_er5356", "ER5356", 219, 278, 10.5),
    ("alzahrani2025_6082_er4043", "ER4043", 186, 239, 7.5),
    ("alzahrani2025_6082_er4047", "ER4047", 159, 204, 5.2),
]:
    add(pid, ALZAHRANI, alloy_family="Al6082", base_alloy="EN AW-6082", tig_variant="standard",
        filler=filler, current_A=120, voltage_V=14, travel_speed_mm_min=150,
        gas_flow_L_min=12, electrode="tungsten EWTh-2 2.4mm", thickness_mm=6,
        bevel_angle_deg=30, root_gap_mm=2, yield_MPa=yield_, uts_MPa=uts, elongation_pct=el)

JAMROZIK = "Jamrozik et al. 2021, Materials 14(2):442"
for pid, alloy, current, speed, hi, hv in [
    ("jamrozik2021_inconel600_a1", "Inconel600", 35, 180, 0.06858, 160),
    ("jamrozik2021_inconel600_a2", "Inconel600", 40, 180, 0.0816, 153),
    ("jamrozik2021_inconel600_a3", "Inconel600", 30, 180, 0.0552, 162),
    ("jamrozik2021_inconel600_a4", "Inconel600", 25, 180, 0.045, 165),
    ("jamrozik2021_inconel600_val53", "Inconel600", 50, 240, 0.07213, 158),
    ("jamrozik2021_inconel600_val54", "Inconel600", 50, 240, 0.07221, 157),
    ("jamrozik2021_inconel600_val57", "Inconel600", 50, 420, 0.05148, 162),
    ("jamrozik2021_inconel600_val58", "Inconel600", 50, 420, 0.05149, 163),
    ("jamrozik2021_inconel625_b1", "Inconel625", 50, 180, 0.111, 237),
    ("jamrozik2021_inconel625_b2", "Inconel625", 40, 180, 0.0816, 246),
    ("jamrozik2021_inconel625_b3", "Inconel625", 35, 180, 0.06858, 244),
    ("jamrozik2021_inconel625_b4", "Inconel625", 45, 180, 0.0945, 241),
    ("jamrozik2021_inconel718_c1", "Inconel718", 35, 180, 0.06858, 272),
    ("jamrozik2021_inconel718_c2", "Inconel718", 40, 180, 0.0812, 282),
    ("jamrozik2021_inconel718_c3", "Inconel718", 30, 180, 0.0552, 254),
    ("jamrozik2021_inconel718_c4", "Inconel718", 25, 180, 0.045, 255),
]:
    add(pid, JAMROZIK, alloy_family=alloy, base_alloy=alloy, tig_variant="autogenous",
        gas_flow_L_min=12, electrode="WT20 2.4mm tungsten", thickness_mm=1,
        current_A=current, travel_speed_mm_min=speed, heat_input_kJ_mm=hi, hardness_HV=hv)

PAN2023B = "Pan et al. 2023, Materials 16(13):4864"
for pid, current, yield_, uts in [
    ("pan2023b_6061_100a", 100, 139.5, 239.2),
    ("pan2023b_6061_140a", 140, 100.5, 242.3),
    ("pan2023b_6061_170a", 170, 97.5, 233.8),
    ("pan2023b_6061_220a", 220, 112.5, 235.5),
]:
    add(pid, PAN2023B, alloy_family="Al6061", base_alloy="6061-T6", tig_variant="standard",
        filler="ER4043", voltage_V=20, travel_speed_mm_min=180, thickness_mm=2,
        current_A=current, yield_MPa=yield_, uts_MPa=uts)

GENEROSO = "Generoso et al. 2023, Materials 16(21):6870"
GENEROSO_TABLE = [
    ("adj04", 759.12, 14, 744.69, 10), ("adj07", 753.15, 13, 740.52, 11),
    ("adj13", 758.84, 14, 758.41, 16), ("adj14", 775.77, 13, 742.98, 9),
    ("adj15", 752.41, 8, 750.30, 9), ("adj16", 743.49, 12, 735.38, 10),
    ("adj22", 766.19, 18, 761.70, 28), ("adj23", 768.35, 27, 759.29, 26),
    ("adj24", 747.3, 10, 747.88, 10), ("adj25", 753.08, 16, 756.77, 16),
    ("adj26", 770.22, 28, 749.04, 15), ("adj27", 737.29, 8, 734.57, 8),
]
for tag, uts1, el1, uts2, el2 in GENEROSO_TABLE:
    for s, uts, el in [("s1", uts1, el1), ("s2", uts2, el2)]:
        add(f"generoso2023_duplex_{tag}_{s}", GENEROSO, alloy_family="duplex_2205",
            base_alloy="UNS S31803", tig_variant="pulsed", thickness_mm=2.7,
            travel_speed_mm_min=250, uts_MPa=uts, elongation_pct=el)

TAKAHASHI = "Takahashi et al. 2024, Materials 17(2):440"
for pid, yield_, uts, fs in [
    ("takahashi2024_maraging_bm_proxy", 2113, 2159, 7.9),
    ("takahashi2024_maraging_haz_proxy", 2003, 2103, 4.0),
]:
    add(pid, TAKAHASHI, alloy_family="maraging_18Ni300", base_alloy="18Ni-300 maraging steel",
        tig_variant="standard", current_A=35, voltage_V=20, n_passes=3,
        E_GPa=195, yield_MPa=yield_, uts_MPa=uts, fracture_strain_pct=fs, hardness_HV=561)

HAN2024 = "Han et al. 2024, Materials 17(12):2857"
for pid, root_gap, filler, uts, el in [
    ("han2024_in690_in718_joint1", 0, None, 603, 29.8),
    ("han2024_in690_in718_joint2", 0.5, "IN718 strip 0.5mm", 598, 31.25),
    ("han2024_in690_in718_joint3", 1.0, "IN718 strip 1.0mm", 627, 35.4),
    ("han2024_in690_in718_joint4", 1.25, "IN718 strip 1.25mm", 624, 33.5),
]:
    add(pid, HAN2024, alloy_family="Inconel690", base_alloy="Inconel 690", tig_variant="hybrid",
        filler=filler, current_A=52, travel_speed_mm_min=100, gas_flow_L_min=15,
        root_gap_mm=root_gap, uts_MPa=uts, elongation_pct=el)

# --- Batch 4 ---

CHENG = "Cheng et al. 2025, Materials 18:2937"
add("cheng2025_ti6al4v_weld", CHENG, alloy_family="Ti6Al4V", base_alloy="TC4 (Ti-6Al-4V)",
    tig_variant="hybrid", filler="TC4 wire 1.6mm", electrode="tungsten 3.2mm",
    voltage_V=12, gas_flow_L_min=15, thickness_mm=16, haz_width_mm=0.5,
    uts_MPa=870, elongation_pct=17.1)

FEI2019 = "Fei et al. 2019, Metals 9(12):1327"
for pid, current, voltage, speed, hi, uts, el in [
    ("fei2019_armor500_test1", 450, 16.41, 342, 0.778, 1116, 6.47),
    ("fei2019_armor500_test3", 480, 16.69, 342, 0.842, 1072.7, 7.65),
    ("fei2019_armor500_test4", 510, 17.11, 342, 0.918, 1081, 10.82),
    ("fei2019_armor500_test5", 450, 16.59, 300, 0.896, 1106, 11.25),
    ("fei2019_armor500_test6", 450, 16.44, 260, 1.022, 1070.6, 12.41),
    ("fei2019_armor500_test7", 450, 16.57, 240, 1.116, 998, 11.75),
]:
    add(pid, FEI2019, alloy_family="Armour500", base_alloy="500-grade armour steel",
        tig_variant="autogenous", gas_flow_L_min=20, electrode="lanthanated tungsten 6.4mm",
        thickness_mm=6.2, n_passes=1, current_A=current, voltage_V=voltage,
        travel_speed_mm_min=speed, heat_input_kJ_mm=hi, uts_MPa=uts, elongation_pct=el)

DAK2025B = "Dak, Guguloth, Sirohi, Adin & Pandey 2024/2025, J. Mater. Eng. Perform. 34(11):10659-10684"
for pid, yield_, uts, el in [
    ("dak2025b_p92_304l_25c", 228, 630, 34),
    ("dak2025b_p92_304l_450c", 150, 454, 14),
    ("dak2025b_p92_304l_550c", 135, 382, 15),
    ("dak2025b_p92_304l_650c", 120, 240, 8.5),
    ("dak2025b_p92_304l_750c", 105, 148, 9.5),
    ("dak2025b_p92_304l_850c", 38, 50, 20),
]:
    add(pid, DAK2025B, alloy_family="P92_SS304L_dissimilar",
        base_alloy="P92/AISI 304L dissimilar", tig_variant="standard", filler="ERNiFeCr-2",
        bevel_angle_deg=37.5, n_passes=4, gas_flow_L_min=14, electrode="EWTh-2 3.2mm",
        heat_input_kJ_mm=3.562, yield_MPa=yield_, uts_MPa=uts, elongation_pct=el)

RHODE = "Rhode et al. 2024, Welding in the World 68:1563-1573"
add("rhode2024_hea_ss304_cr", RHODE, alloy_family="HEA_CoCrFeMnNi_SS304_dissimilar",
    base_alloy="CoCrFeMnNi HEA (cold-rolled) / AISI 304 dissimilar", tig_variant="pulsed",
    voltage_V=10, travel_speed_mm_min=300, gas_flow_L_min=15, heat_input_kJ_mm=0.13,
    thickness_mm=1.2, haz_width_mm=4, yield_MPa=286, uts_MPa=529, elongation_pct=13)
add("rhode2024_hea_ss304_ht", RHODE, alloy_family="HEA_CoCrFeMnNi_SS304_dissimilar",
    base_alloy="CoCrFeMnNi HEA (heat-treated) / AISI 304 dissimilar", tig_variant="pulsed",
    voltage_V=10, travel_speed_mm_min=300, gas_flow_L_min=15, heat_input_kJ_mm=0.13,
    thickness_mm=1.2, yield_MPa=286, uts_MPa=580, elongation_pct=19)

# heat_input_kJ_mm is not a raw-CSV column (Task 5 schema); fold it into
# nothing -- it's a Specimen field computed/consumed downstream, but the
# RAW csv (Task 5) only has the columns in COLS. Drop any stray key here
# so we fail loudly if one slipped through instead of silently writing an
# extra column.
for r in rows:
    assert set(r.keys()) == set(COLS), f"row {r['paper_id']} has unexpected keys: {set(r.keys()) - set(COLS)}"

print(f"Prepared {len(rows)} rows")

_already_appended_ids = set()
with open("data/raw_extracted_specimens.csv", newline="", encoding="utf-8") as f:
    _already_appended_ids = {r["paper_id"] for r in csv.DictReader(f)}
_dupes = [r["paper_id"] for r in rows if r["paper_id"] in _already_appended_ids]
if _dupes:
    raise SystemExit(
        f"Refusing to append: {len(_dupes)} paper_id(s) already present in "
        f"the CSV (this script has already been run once) -- {_dupes[:5]}..."
    )

with open("data/raw_extracted_specimens.csv", "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=COLS)
    for r in rows:
        writer.writerow(r)

print("Appended.")
