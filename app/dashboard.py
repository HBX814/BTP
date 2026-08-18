"""Gradio dashboard: two directions over one dataset and one set of trained models.

The **forward** tab mirrors the reference architecture's flow -- input data, ML
models, predicted properties, curve. The user supplies process and geometry; alloy
constants and parent-metal strengths are looked up from the materials reference, and
the modulus is knocked down to the test temperature, so nothing has to be typed that
the pipeline already knows.

The **inverse** tab runs it backwards: target properties in, welding recipes out, by
searching the same trained forward model with NSGA-II. Both tabs share one loaded set
of models, so adding the second cost no startup time.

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

from src.inverse.predictor import InverseDesigner
from src.inverse.search import DesignTargets, FixedContext
from src.models.predictor import CurvePredictor

warnings.filterwarnings("ignore")

CURVE_COLOR = "#c0392b"
ANCHOR_COLOR = "#1f3a93"

# Built lazily, not at import. Constructing the predictor loads the dataset and the
# saved models. Doing it at import meant that work happened before any progress
# message could print, so a launch that was working looked indistinguishable from a
# hang and pressing Ctrl+C produced a traceback inside `import gradio`. Measured
# startup is 4-12 s and variable, dominated by the gradio import rather than by
# anything here.
_PREDICTOR: CurvePredictor | None = None
_OPTIONS: dict | None = None
_DESIGNER: InverseDesigner | None = None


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


def get_designer() -> InverseDesigner:
    """The inverse designer, sharing the forward tab's already-loaded models.

    Passing the existing predictor rather than letting ``InverseDesigner`` build its
    own is what keeps startup at one model load for both tabs; it also shares the
    modeling table, which is otherwise re-read and re-merged.
    """
    global _DESIGNER
    if _DESIGNER is None:
        _DESIGNER = InverseDesigner(forward=get_predictor())
    return _DESIGNER


def _default(options: list[str], preferred: str) -> str:
    return preferred if preferred in options else (options[0] if options else "")


IDENTIFIABILITY_LABELS = {
    "searched": "searched for",
    "derived": "derived exactly",
    "lookup": "looked up from the alloy",
    "user_set": "you set it",
    "not_determinable": "not determinable",
}


def identifiability_panel() -> pd.DataFrame:
    """How each quantity on a recipe card was obtained, with the evidence for it.

    Shown beside every result rather than buried in the report, because the whole
    point of the taxonomy is that a user can see which numbers were recovered, which
    they supplied, and which this dataset simply cannot give them.
    """
    table = get_designer().identifiability()
    return pd.DataFrame(
        {
            "Quantity": table["parameter"],
            "How obtained": table["role"]
            .map(IDENTIFIABILITY_LABELS)
            .fillna(table["role"]),
            "UTS swing (MPa)": table["uts_swing_MPa"].round(1),
            "Rows": table["n_rows"],
            "Papers": table["n_papers"],
            "Basis": table["basis"],
        }
    ).reset_index(drop=True)


def design_recipe(
    alloy_family,
    tig_variant,
    post_weld_condition,
    repair_condition,
    test_temp_C,
    thickness_mm,
    bevel_angle_deg,
    gas_flow_L_min,
    target_yield_MPa,
    target_uts_MPa,
    target_elongation_pct,
    population_size,
    generations,
):
    """Search for recipes, and draw the curve the best one is predicted to produce."""
    targets = DesignTargets(
        yield_MPa=target_yield_MPa or None,
        uts_MPa=target_uts_MPa or None,
        elongation_pct=target_elongation_pct or None,
    )
    if not targets.specified():
        return (
            None,
            None,
            identifiability_panel(),
            "**Set at least one target** - yield strength, ultimate strength or "
            "elongation - and the search will look for welding parameters that reach "
            "it. A slider at zero means *ignore this property*.",
        )

    context = FixedContext(
        alloy_family=alloy_family,
        thickness_mm=thickness_mm,
        test_temp_C=test_temp_C,
        post_weld_condition=post_weld_condition,
        tig_variant=tig_variant,
        gas_flow_L_min=gas_flow_L_min,
        bevel_angle_deg=bevel_angle_deg,
        repair_condition=repair_condition,
    )
    result = get_designer().design(
        targets,
        context,
        population_size=int(population_size),
        generations=int(generations),
    )

    # The top recipe pushed back through the forward pipeline, so the curve shown is
    # produced by the same path the search optimised against rather than by a second
    # rendering of the same numbers. It also exercises NSGA-II anchor refinement,
    # which the search's batch path skips -- so a recipe the search liked but the
    # full forward path turns into a different curve shows up here.
    best = result.recipes[0]
    prediction = get_predictor().predict(
        refine=True,
        **context.to_row_kwargs(),
        current_A=best.current_A,
        voltage_V=best.voltage_V,
        travel_speed_mm_min=best.travel_speed_mm_min,
        root_gap_mm=best.root_gap_mm,
        n_passes=best.n_passes,
        filler=best.filler,
    )

    notes = [f"**{result.verdict}**", ""]
    comparison = " | ".join(
        f"{name.replace('_MPa', '').replace('_pct', '').replace('_', ' ')}: "
        f"asked {want:.0f}, got {best.achieved[name]:.0f} "
        f"({100 * best.errors[name]:+.1f} %)"
        for name, want in targets.specified().items()
    )
    notes.append(f"- **Top recipe against the request** - {comparison}")
    notes.append(
        "- Objective weights are the manifest's cross-validated R-squared: "
        + ", ".join(f"{name} {value:.3f}" for name, value in result.weights.items())
        + ", so a ductility target pulls least because its model is weakest."
    )
    for warning in result.warnings:
        notes.append(f"- {warning}")
    notes.append(
        "- Every recipe carries the forward model's own held-out error (MAE 101 MPa "
        "on UTS, 78 MPa on yield). The spread across recipes is a lower bound on how "
        "many procedures reach these properties, not a confidence interval."
    )

    return (
        plot_curve(prediction),
        result.as_frame(),
        identifiability_panel(),
        "\n".join(notes),
    )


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
    designer_options = get_designer().input_options()
    with gr.Blocks(title="TIG Weld Stress-Strain Predictor") as demo:
        gr.Markdown(
            "# TIG Weld Stress-Strain Curve Predictor\n"
            "Two directions over one dataset and one set of trained models. "
            "**Forward**: set the welding parameters and the predicted engineering "
            "stress-strain curve is reconstructed from the predicted mechanical "
            "properties. **Inverse**: set the properties you need and the same models "
            "are searched for welding parameters that reach them.\n\n"
            "Alloy constants and parent-metal strengths are looked up automatically; "
            "the elastic modulus is corrected for test temperature."
        )

        with gr.Tabs():
            with gr.Tab("Forward: parameters -> curve"):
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

            with gr.Tab("Inverse: properties -> parameters"):
                gr.Markdown(
                    "Set the properties you need. The trained forward model is "
                    "searched with NSGA-II for welding parameters that reach them, "
                    "and the family of recipes that do is returned - not a single "
                    "answer, because many procedures reach the same properties.\n\n"
                    "**Bevel angle and repair condition are yours to set, not "
                    "predicted.** Neither is recoverable from mechanical properties "
                    "in this corpus, and HAZ width is not determinable at all. The "
                    "panel below the recipes shows the measured evidence for each."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Target properties")
                        target_yield = gr.Slider(
                            0, 2200, value=330, step=10,
                            label="Target yield strength (MPa)",
                            info="0 to ignore this property",
                        )
                        target_uts = gr.Slider(
                            0, 2200, value=560, step=10,
                            label="Target ultimate strength (MPa)",
                            info="0 to ignore this property",
                        )
                        target_elongation = gr.Slider(
                            0, 60, value=30, step=0.5,
                            label="Target elongation (%)",
                            info="Total elongation at fracture. 0 to ignore",
                        )

                        gr.Markdown("### Joint you are welding")
                        inv_alloy = gr.Dropdown(
                            designer_options["alloy_family"],
                            value=_default(designer_options["alloy_family"], "SS304"),
                            label="Alloy family",
                        )
                        inv_variant = gr.Dropdown(
                            designer_options["tig_variant"],
                            value=_default(designer_options["tig_variant"], "standard"),
                            label="TIG variant",
                        )
                        inv_pwht = gr.Dropdown(
                            designer_options["post_weld_condition"],
                            value=_default(
                                designer_options["post_weld_condition"], "as_welded"
                            ),
                            label="Post-weld condition",
                        )
                        inv_repair = gr.Dropdown(
                            designer_options["repair_condition"],
                            value="R0",
                            label="Repair condition",
                            info="You set this - it is not recoverable from properties",
                        )
                        inv_temp = gr.Slider(
                            25, 900, value=25, step=25, label="Test temperature (C)"
                        )
                        inv_thickness = gr.Slider(
                            1, 20, value=6, step=0.5, label="Plate thickness (mm)",
                            info="Also caps the root size the search may recommend",
                        )
                        inv_bevel = gr.Slider(
                            0, 90, value=60, step=5, label="Bevel angle (deg)",
                            info="You set this - 0.4 MPa of signal in the data",
                        )
                        inv_gas = gr.Slider(
                            5, 25, value=12, step=0.5,
                            label="Shielding gas flow (L/min)",
                        )

                        gr.Markdown("### Search budget")
                        inv_population = gr.Slider(
                            20, 120, value=60, step=10, label="Population"
                        )
                        inv_generations = gr.Slider(
                            10, 120, value=60, step=10, label="Generations"
                        )
                        design_button = gr.Button(
                            "Find welding parameters", variant="primary"
                        )

                    with gr.Column(scale=2):
                        inv_verdict = gr.Markdown()
                        inv_recipes = gr.Dataframe(
                            label="Recipes that reach the target (balanced choice first)",
                            wrap=True,
                        )
                        inv_plot = gr.Plot(
                            label="Curve the top recipe is predicted to produce"
                        )
                        inv_identifiability = gr.Dataframe(
                            label="How each quantity was obtained, and the evidence",
                            wrap=True,
                        )

                design_inputs = [
                    inv_alloy, inv_variant, inv_pwht, inv_repair, inv_temp,
                    inv_thickness, inv_bevel, inv_gas,
                    target_yield, target_uts, target_elongation,
                    inv_population, inv_generations,
                ]
                design_outputs = [
                    inv_plot, inv_recipes, inv_identifiability, inv_verdict,
                ]
                # Button only, unlike the forward tab, which recomputes on every
                # slider release: a search is seconds of work, so firing it on each
                # intermediate value would queue runs the user did not ask for.
                design_button.click(
                    fn=design_recipe, inputs=design_inputs, outputs=design_outputs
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
    print("  (takes 4-12 s, mostly importing gradio)", flush=True)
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
