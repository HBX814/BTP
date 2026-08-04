"""Gradio dashboard: welding parameters in, predicted stress-strain curve out.

Mirrors the reference architecture's flow -- input data, ML models, predicted
properties, curve -- as a single screen. The user supplies process and geometry;
alloy constants and parent-metal strengths are looked up from the materials
reference, and the modulus is knocked down to the test temperature, so nothing has
to be typed that the pipeline already knows.

Run with:  python -m app.dashboard        (add --share for a public link)
"""

from __future__ import annotations

import argparse
import warnings

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.models.predictor import CurvePredictor

warnings.filterwarnings("ignore")

CURVE_COLOR = "#c0392b"
ANCHOR_COLOR = "#1f3a93"

# Built lazily, not at import. Constructing the predictor loads the dataset and the
# saved models, which takes a few seconds -- and on a OneDrive-synced project path it
# can stall far longer behind the sync filter. Doing it at import meant all of that
# happened before any progress message could print, so a launch that was working
# looked indistinguishable from a hang, and pressing Ctrl+C produced a traceback
# inside `import gradio`.
_PREDICTOR: CurvePredictor | None = None
_OPTIONS: dict | None = None


def get_predictor() -> CurvePredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        print("  loading dataset and trained models...", flush=True)
        _PREDICTOR = CurvePredictor()
        source = "saved artifacts" if _PREDICTOR.loaded_from_disk else "a fresh fit"
        print(f"  models ready (from {source})", flush=True)
    return _PREDICTOR


def get_options() -> dict:
    global _OPTIONS
    if _OPTIONS is None:
        _OPTIONS = get_predictor().input_options()
    return _OPTIONS


def _default(options: list[str], preferred: str) -> str:
    return preferred if preferred in options else (options[0] if options else "")


def plot_curve(prediction) -> plt.Figure:
    """Curve with the yield, ultimate and fracture points marked, as in the figure."""
    curve = prediction.curve
    scalars = prediction.scalars

    figure, axis = plt.subplots(figsize=(7.2, 5.0))
    axis.plot(curve.strain_pct, curve.stress_MPa, "-", lw=2.4, color=CURVE_COLOR,
              label="predicted curve", zorder=3)

    points = [
        (scalars["yield_strain_pct"], scalars["yield_MPa"], r"$\sigma_y$", "o"),
        (scalars["uniform_strain_pct"], scalars["uts_MPa"], r"$\sigma_u$", "s"),
        (scalars["fracture_strain_pct"], scalars["fracture_MPa"], r"$\sigma_f$", "D"),
    ]
    for strain, stress, label, marker in points:
        axis.plot(strain, stress, marker, ms=8, color=ANCHOR_COLOR, zorder=4)
        axis.annotate(
            f"{label}\n{stress:.0f} MPa",
            xy=(strain, stress),
            xytext=(6, -18),
            textcoords="offset points",
            fontsize=9,
            color=ANCHOR_COLOR,
        )
        axis.plot([strain, strain], [0, stress], ":", lw=0.9, color=ANCHOR_COLOR, alpha=0.6)
        axis.plot([0, strain], [stress, stress], ":", lw=0.9, color=ANCHOR_COLOR, alpha=0.6)

    # Elastic slope guide, so the reported E is visible on the plot.
    elastic_limit = prediction.anchors.elastic_limit_strain_pct()
    guide_strain = min(elastic_limit * 3.0, curve.strain_pct[-1] * 0.12)
    axis.plot(
        [0, guide_strain],
        [0, 10.0 * scalars["E_GPa"] * guide_strain],
        "--", lw=1.2, color="#666666",
        label=f"elastic slope E = {scalars['E_GPa']:.0f} GPa",
    )

    axis.set_xlabel("Engineering strain (%)", fontsize=11)
    axis.set_ylabel("Engineering stress (MPa)", fontsize=11)
    axis.set_xlim(left=0)
    axis.set_ylim(bottom=0)
    axis.grid(alpha=0.25, lw=0.5)
    axis.legend(fontsize=9, loc="lower right")
    axis.set_title(
        f"$K$ = {scalars['hollomon_K']:.0f} MPa,  $n$ = {scalars['hollomon_n']:.3f},  "
        f"toughness = {scalars['toughness_MJ_m3']:.1f} MJ/m$^3$",
        fontsize=10,
    )
    figure.tight_layout()
    return figure


def predict(
    alloy_family,
    tig_variant,
    post_weld_condition,
    repair_condition,
    test_temp_C,
    current_A,
    voltage_V,
    travel_speed_mm_min,
    gas_flow_L_min,
    thickness_mm,
    bevel_angle_deg,
    root_gap_mm,
    n_passes,
    use_nsga,
):
    prediction = get_predictor().predict(
        refine=use_nsga,
        alloy_family=alloy_family,
        tig_variant=tig_variant,
        post_weld_condition=post_weld_condition,
        repair_condition=repair_condition,
        test_temp_C=test_temp_C,
        current_A=current_A,
        voltage_V=voltage_V,
        travel_speed_mm_min=travel_speed_mm_min,
        gas_flow_L_min=gas_flow_L_min,
        thickness_mm=thickness_mm,
        bevel_angle_deg=bevel_angle_deg,
        root_gap_mm=root_gap_mm,
        n_passes=n_passes,
    )

    notes = []
    if prediction.refinement is not None:
        notes.append(
            "**NSGA-II refinement applied.** The independently predicted anchors were "
            f"not mutually consistent. {prediction.refinement.reason}."
        )
    for warning in prediction.warnings:
        if "NSGA-II refined" not in warning:
            notes.append(f"- {warning}")
    if not notes:
        notes.append(
            "Anchors were mutually self-consistent, so NSGA-II was not needed and the "
            "Stage-1 predictions were used unchanged."
        )

    curve_csv = "reports/last_predicted_curve.csv"
    prediction.curve.as_frame().to_csv(curve_csv, index=False)

    return (
        plot_curve(prediction),
        prediction.scalar_table(),
        "\n\n".join(notes),
        curve_csv,
    )


def build_app() -> gr.Blocks:
    options = get_options()
    with gr.Blocks(title="TIG Weld Stress-Strain Predictor") as demo:
        gr.Markdown(
            "# TIG Weld Stress-Strain Curve Predictor\n"
            "Set the welding parameters and the predicted engineering stress-strain "
            "curve is reconstructed from the predicted mechanical properties. "
            "Alloy constants and parent-metal strengths are looked up automatically; "
            "the elastic modulus is corrected for test temperature."
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Material and condition")
                alloy_family = gr.Dropdown(
                    options["alloy_family"],
                    value=_default(options["alloy_family"], "SS304"),
                    label="Alloy family",
                )
                tig_variant = gr.Dropdown(
                    options["tig_variant"],
                    value=_default(options["tig_variant"], "standard"),
                    label="TIG variant",
                )
                post_weld_condition = gr.Dropdown(
                    options["post_weld_condition"],
                    value=_default(options["post_weld_condition"], "as_welded"),
                    label="Post-weld condition",
                )
                repair_condition = gr.Dropdown(
                    options["repair_condition"],
                    value=_default(options["repair_condition"], "none"),
                    label="Repair condition",
                )
                test_temp_C = gr.Slider(
                    25, 900, value=25, step=25, label="Test temperature (C)",
                    info="Elevated-temperature data exists up to 850 C",
                )

                gr.Markdown("### Welding parameters")
                current_A = gr.Slider(50, 350, value=150, step=5, label="Current (A)")
                voltage_V = gr.Slider(8, 30, value=14, step=0.5, label="Voltage (V)")
                travel_speed_mm_min = gr.Slider(
                    30, 500, value=150, step=5, label="Travel speed (mm/min)"
                )
                gas_flow_L_min = gr.Slider(
                    5, 25, value=12, step=0.5, label="Shielding gas flow (L/min)"
                )

                gr.Markdown("### Joint geometry")
                thickness_mm = gr.Slider(1, 20, value=6, step=0.5, label="Plate thickness (mm)")
                bevel_angle_deg = gr.Slider(0, 90, value=60, step=5, label="Bevel angle (deg)")
                root_gap_mm = gr.Slider(0, 5, value=1.5, step=0.1, label="Root gap (mm)")
                n_passes = gr.Slider(1, 8, value=2, step=1, label="Number of passes")

                use_nsga = gr.Checkbox(
                    value=True,
                    label="Apply NSGA-II refinement when anchors are inconsistent",
                )
                run = gr.Button("Predict curve", variant="primary")

            with gr.Column(scale=2):
                plot = gr.Plot(label="Predicted stress-strain curve")
                table = gr.Dataframe(
                    label="Predicted properties",
                    headers=["Property", "Value", "Unit"],
                    wrap=True,
                )
                notes = gr.Markdown()
                download = gr.File(label="Predicted curve (CSV)")

        inputs = [
            alloy_family, tig_variant, post_weld_condition, repair_condition,
            test_temp_C, current_A, voltage_V, travel_speed_mm_min, gas_flow_L_min,
            thickness_mm, bevel_angle_deg, root_gap_mm, n_passes, use_nsga,
        ]
        outputs = [plot, table, notes, download]

        run.click(fn=predict, inputs=inputs, outputs=outputs)
        # Recompute when a dropdown changes or a slider is released, so the curve
        # tracks the inputs without firing on every intermediate slider value.
        for component in inputs:
            event = (
                component.release
                if isinstance(component, gr.Slider)
                else component.change
            )
            event(fn=predict, inputs=inputs, outputs=outputs)

        demo.load(fn=predict, inputs=inputs, outputs=outputs)

        gr.Markdown(
            "---\n"
            "**How to read this.** Under leave-one-paper-out cross validation the "
            "underlying models reach R-squared 0.93 for yield strength and 0.84 for "
            "ultimate strength, and the curve shape is reproduced to about 4.5 % of "
            "peak stress when the anchor values are correct. End-to-end curve error is "
            "roughly three times that, because it is dominated by anchor prediction "
            "rather than by curve construction.\n\n"
            "The elastic branch is drawn analytically from the reference modulus. It is "
            "**not** learned from the source figures: those plot crosshead displacement, "
            "so their apparent modulus is a median of 0.11x the handbook value and their "
            "elastic regions are fixture compliance rather than specimen strain."
        )
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="TIG weld stress-strain dashboard")
    parser.add_argument("--share", action="store_true", help="create a public link")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open a browser window"
    )
    arguments = parser.parse_args()

    # Announce the URL explicitly. Gradio's own banner can be swallowed when stdout
    # is redirected or buffered, which makes a server that is running perfectly look
    # like it failed to start -- nothing is printed and no window appears.
    url = f"http://127.0.0.1:{arguments.port}"
    print("Starting the TIG weld dashboard.", flush=True)
    print("  (first launch takes ~10-30 s; longer if OneDrive is syncing)", flush=True)
    demo = build_app()
    print(f"\n  Dashboard running at: {url}", flush=True)
    print("  Press Ctrl+C to stop.\n", flush=True)

    demo.launch(
        share=arguments.share,
        server_port=arguments.port,
        # Open the browser by default: without this the user is left staring at a
        # silent terminal wondering whether anything happened.
        inbrowser=not arguments.no_browser,
        show_error=True,
        quiet=False,
    )


if __name__ == "__main__":
    main()
