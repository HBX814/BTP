import pandas as pd


def generate_dataset_report(dataset_csv_path: str, output_path: str) -> None:
    df = pd.read_csv(dataset_csv_path)

    lines = ["# Dataset Report", ""]
    lines.append(f"Row count: {len(df)}")
    lines.append("")

    lines.append("## Rows per alloy_family")
    for family, count in df["alloy_family"].value_counts().items():
        lines.append(f"- {family}: {count}")
    lines.append("")

    lines.append("## Missing-value percentage per column")
    missing_pct = (df.isna().mean() * 100).round(1)
    for column, pct in missing_pct.items():
        lines.append(f"- {column}: {pct}%")
    lines.append("")

    lines.append("## Target summary statistics")
    for target in ["E_GPa", "yield_MPa", "uts_MPa", "elongation_pct", "hardness_HV"]:
        if target in df.columns and df[target].notna().any():
            lines.append(
                f"- {target}: min={df[target].min():.1f}, "
                f"max={df[target].max():.1f}, mean={df[target].mean():.1f}, "
                f"n={df[target].notna().sum()}"
            )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
