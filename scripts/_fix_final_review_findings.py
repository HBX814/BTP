"""One-off script: apply final-whole-branch-review fixes to
data/raw_extracted_specimens.csv.

1. Adds a `heat_input_kJ_mm` column (appended at the end -- existing
   column order is unchanged) and backfills it for rows whose source
   paper reported it directly, per Specimen's existing field.
2. Fixes a transcription bug: 16 Jamrozik et al. 2021 rows were missing
   voltage_V even though the source paper reports it per-row.

Safe to delete after the CSV is committed.
"""
import csv

RAW_PATH = "data/raw_extracted_specimens.csv"

HEAT_INPUT = {
    # Saha et al. 2025 -- 50-row DOE sweep, heat input is a reported column
    "saha2025_ss304h_run01": 0.768, "saha2025_ss304h_run02": 0.768,
    "saha2025_ss304h_run03": 0.768, "saha2025_ss304h_run04": 0.768,
    "saha2025_ss304h_run05": 1.119, "saha2025_ss304h_run06": 1.119,
    "saha2025_ss304h_run07": 1.119, "saha2025_ss304h_run08": 1.119,
    "saha2025_ss304h_run09": 0.943, "saha2025_ss304h_run10": 0.943,
    "saha2025_ss304h_run11": 0.943, "saha2025_ss304h_run12": 0.943,
    "saha2025_ss304h_run13": 0.768, "saha2025_ss304h_run14": 1.119,
    "saha2025_ss304h_run15": 0.943, "saha2025_ss304h_run16": 0.943,
    "saha2025_ss304h_run17": 0.943, "saha2025_ss304h_run18": 0.943,
    "saha2025_ss304h_run19": 0.943, "saha2025_ss304h_run20": 0.943,
    "saha2025_ss304h_run21": 1.18, "saha2025_ss304h_run22": 1.18,
    "saha2025_ss304h_run23": 1.18, "saha2025_ss304h_run24": 1.18,
    "saha2025_ss304h_run25": 0.964,
    "saha2025_ss304h_run26": 1.264, "saha2025_ss304h_run27": 1.264,
    "saha2025_ss304h_run28": 1.264, "saha2025_ss304h_run29": 1.264,
    "saha2025_ss304h_run30": 1.01,
    "saha2025_ss304h_run31": 1.337, "saha2025_ss304h_run32": 1.337,
    "saha2025_ss304h_run33": 1.337, "saha2025_ss304h_run34": 1.337,
    "saha2025_ss304h_run35": 1.52, "saha2025_ss304h_run36": 1.52,
    "saha2025_ss304h_run37": 1.52, "saha2025_ss304h_run38": 1.52,
    "saha2025_ss304h_run39": 1.458, "saha2025_ss304h_run40": 1.458,
    "saha2025_ss304h_run41": 1.458, "saha2025_ss304h_run42": 1.458,
    "saha2025_ss304h_run43": 1.337, "saha2025_ss304h_run44": 1.52,
    "saha2025_ss304h_run45": 1.458, "saha2025_ss304h_run46": 1.458,
    "saha2025_ss304h_run47": 1.458, "saha2025_ss304h_run48": 1.458,
    "saha2025_ss304h_run49": 1.458, "saha2025_ss304h_run50": 1.458,
    # Jamrozik et al. 2021 -- reported as "linear energy" (J/mm) / 1000
    "jamrozik2021_inconel600_a1": 0.06858, "jamrozik2021_inconel600_a2": 0.0816,
    "jamrozik2021_inconel600_a3": 0.0552, "jamrozik2021_inconel600_a4": 0.045,
    "jamrozik2021_inconel600_val53": 0.07213, "jamrozik2021_inconel600_val54": 0.07221,
    "jamrozik2021_inconel600_val57": 0.05148, "jamrozik2021_inconel600_val58": 0.05149,
    "jamrozik2021_inconel625_b1": 0.111, "jamrozik2021_inconel625_b2": 0.0816,
    "jamrozik2021_inconel625_b3": 0.06858, "jamrozik2021_inconel625_b4": 0.0945,
    "jamrozik2021_inconel718_c1": 0.06858, "jamrozik2021_inconel718_c2": 0.0812,
    "jamrozik2021_inconel718_c3": 0.0552, "jamrozik2021_inconel718_c4": 0.045,
    # Dak & Pandey 2022 -- reported per-groove total heat input
    "dak2022_p92_304l_vgroove_aw": 3.158, "dak2022_p92_304l_vgroove_pwht": 3.158,
    "dak2022_p92_304l_narrowgroove_aw": 2.754, "dak2022_p92_304l_narrowgroove_pwht": 2.754,
    # Dak et al. 2024/2025 -- reported total heat input (same joint, all temps)
    "dak2025b_p92_304l_25c": 3.562, "dak2025b_p92_304l_450c": 3.562,
    "dak2025b_p92_304l_550c": 3.562, "dak2025b_p92_304l_650c": 3.562,
    "dak2025b_p92_304l_750c": 3.562, "dak2025b_p92_304l_850c": 3.562,
    # Rhode et al. 2024 -- reported calculated heat input
    "rhode2024_hea_ss304_cr": 0.13, "rhode2024_hea_ss304_ht": 0.13,
    # Fei et al. 2019 -- reported per-test heat input (kept even though
    # build_dataset could approximate it from V/I/speed, since the paper's
    # own figure is the authoritative one, not a formula reconstruction)
    "fei2019_armor500_test1": 0.778, "fei2019_armor500_test3": 0.842,
    "fei2019_armor500_test4": 0.918, "fei2019_armor500_test5": 0.896,
    "fei2019_armor500_test6": 1.022, "fei2019_armor500_test7": 1.116,
}

JAMROZIK_VOLTAGE = {
    "jamrozik2021_inconel600_a1": 9.8, "jamrozik2021_inconel600_a2": 10.2,
    "jamrozik2021_inconel600_a3": 9.2, "jamrozik2021_inconel600_a4": 9.0,
    "jamrozik2021_inconel625_b1": 11.1, "jamrozik2021_inconel625_b2": 10.2,
    "jamrozik2021_inconel625_b3": 9.8, "jamrozik2021_inconel625_b4": 10.5,
    "jamrozik2021_inconel718_c1": 9.8, "jamrozik2021_inconel718_c2": 10.2,
    "jamrozik2021_inconel718_c3": 9.2, "jamrozik2021_inconel718_c4": 9.0,
    # val53/54/57/58 voltage was never reported in the paper -- stays blank
}

with open(RAW_PATH, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames + ["heat_input_kJ_mm"]
    rows = list(reader)

seen_heat_input_ids = set()
for row in rows:
    pid = row["paper_id"]
    row["heat_input_kJ_mm"] = HEAT_INPUT.get(pid, "")
    if pid in HEAT_INPUT:
        seen_heat_input_ids.add(pid)
    if pid in JAMROZIK_VOLTAGE:
        assert row["voltage_V"] == "", f"{pid} already has a voltage_V, refusing to overwrite"
        row["voltage_V"] = JAMROZIK_VOLTAGE[pid]

missing = set(HEAT_INPUT) - seen_heat_input_ids
assert not missing, f"paper_ids in HEAT_INPUT not found in CSV: {missing}"

with open(RAW_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print(f"Backfilled heat_input_kJ_mm for {len(seen_heat_input_ids)} rows; "
      f"fixed voltage_V for {len(JAMROZIK_VOLTAGE)} Jamrozik rows.")
