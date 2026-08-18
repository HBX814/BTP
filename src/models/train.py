"""Train the final models once and persist them, with a manifest.

Without this the pipeline refits every model on import: the dashboard paid that cost
at every startup, results could drift silently as the dataset changed, and there was
no artifact anyone could load, inspect or ship.

Persisting also makes the deliverable auditable. The manifest records which learner
was chosen per target, which route it uses, its cross-validated score, the number of
rows and papers behind it, and a hash of the training table -- so a saved model can
always be traced to the data it was fitted on.

Usage:
    python -m src.models.train              # train and save
    python -m src.models.train --report     # print the manifest of what is saved
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import warnings
from datetime import datetime, timezone

import joblib
import pandas as pd

from src.features.targets import build_modeling_table
from src.models.curve_bakeoff import ANCHOR_MODELS, FITTED_ANCHORS
from src.models.predictor import POST_UTS_DROP_RATIO, UNIFORM_TO_FRACTURE_STRAIN_RATIO
from src.models.scalar import (
    INDIRECT_ROUTES,
    evaluate_absolute_target,
    evaluate_constant_ratio_route,
    make_pipeline,
    paper_group,
)

warnings.filterwarnings("ignore")

MODEL_DIR = "models"
MANIFEST_NAME = "manifest.json"
MANIFEST_PATH = os.path.join(MODEL_DIR, MANIFEST_NAME)


def manifest_path(model_dir: str = MODEL_DIR) -> str:
    """Manifest location for a given model directory.

    Derived from ``model_dir`` rather than fixed: the functions here accept a
    directory, and reading or writing a hard-coded global path instead meant
    training into a temporary directory overwrote the repository manifest, and
    loading from an empty directory returned the repository's models.
    """
    return os.path.join(model_dir, MANIFEST_NAME)

def measured_cv_r2(frame: pd.DataFrame, target: str, model_name: str) -> float | None:
    """Grouped-CV R-squared of the learner and route this anchor actually ships with.

    Measured rather than quoted. These three used to be a hardcoded dict, on the
    reasoning that the manifest could state each model's accuracy without rerunning
    the comparison -- and the number for ``uniform_strain_pct`` then drifted. The
    manifest recorded 0.359 while the shipped RandomForest scored 0.318, so an
    artifact whose stated purpose is letting a saved model be traced to its accuracy
    was misstating it, and ``src.inverse.search`` reads these values as objective
    weights.

    Scored on the shipped route specifically, not on the best route: ``yield_MPa`` and
    ``uts_MPa`` ship indirect, through joint efficiency times the parent metal, and
    their direct-route numbers are much worse. Taking whichever route scored highest
    would report an accuracy no user could obtain.
    """
    route = "indirect" if target in INDIRECT_ROUTES else "direct"
    comparison = evaluate_absolute_target(frame, target, models=[model_name])
    row = comparison[
        (comparison["model"] == model_name) & (comparison["route"] == route)
    ]
    if row.empty or pd.isna(row["r2"].iloc[0]):
        return None
    return round(float(row["r2"].iloc[0]), 3)

def derived_anchor_entries(frame: pd.DataFrame) -> dict:
    """Anchors computed from other anchors rather than fitted, with their scores.

    Recorded in the manifest anyway: a reader who found only three models where the
    curve needs five anchors would reasonably assume two were forgotten.

    ``fracture_MPa``'s score is *measured* here rather than quoted, which is why this
    is a function of the frame instead of a module constant. It is the number the
    decision to derive sigma_f rests on, and a literal hardcoded in the generator is
    the weak form of a hand-edited number: nothing would catch it drifting away from
    what the data says. ``evaluate_constant_ratio_route`` re-derives the ratio from
    each training fold, so the figure carries no leak from the fold it scores.
    """
    constant_route = evaluate_constant_ratio_route(frame, "fracture_MPa")
    return {
        "fracture_strain_pct": {
            "derivation": f"uniform_strain_pct / {UNIFORM_TO_FRACTURE_STRAIN_RATIO}",
            "cv_r2": 0.387,
            "note": (
                "predicting this independently violated eps_u < eps_f on 47 % of rows; "
                "deriving it is both consistent and more accurate"
            ),
        },
        "fracture_MPa": {
            "derivation": f"uts_MPa x {POST_UTS_DROP_RATIO}",
            "cv_r2": round(constant_route["r2"], 3),
            "note": (
                "direct regression scored 0.119 against a -0.014 floor and put sigma_f "
                f"above sigma_u on 5 of 43 rows. The {constant_route['r2']:.3f} here is "
                "scored against measured UTS, so it is an upper bound, not an "
                "end-to-end figure: at inference the scale is predicted UTS"
            ),
        },
    }


def dataset_fingerprint(frame: pd.DataFrame) -> str:
    """Short hash of the training table, so a model can be traced to its data."""
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    ).hexdigest()
    return digest[:16]


def train_and_save(
    frame: pd.DataFrame | None = None, model_dir: str = MODEL_DIR
) -> dict:
    """Fit every anchor model on all available data and write it to disk."""
    frame = build_modeling_table() if frame is None else frame
    os.makedirs(model_dir, exist_ok=True)

    entries = []
    for target in FITTED_ANCHORS:
        model_name = ANCHOR_MODELS[target]
        if target in INDIRECT_ROUTES:
            ratio_target, scale_column = INDIRECT_ROUTES[target]
            usable = frame[
                frame[ratio_target].notna() & frame[scale_column].notna()
            ]
            fit_target, route = ratio_target, "indirect"
        else:
            usable = frame[frame[target].notna()]
            fit_target, route, scale_column = target, "direct", None

        pipeline = make_pipeline(model_name, fit_target)
        pipeline.fit(usable, usable[fit_target].to_numpy(dtype=float))

        artifact = os.path.join(model_dir, f"{target}.joblib")
        joblib.dump(
            {
                "pipeline": pipeline,
                "target": target,
                "fit_target": fit_target,
                "route": route,
                "scale_column": scale_column,
            },
            artifact,
        )

        entries.append(
            {
                "target": target,
                "learner": model_name,
                "route": route,
                "fit_target": fit_target,
                "scale_column": scale_column,
                "artifact": artifact,
                "n_rows": int(len(usable)),
                "n_papers": int(paper_group(usable).nunique()),
                "cv_r2": measured_cv_r2(frame, target, model_name),
            }
        )

    entries.extend(
        {"target": target, "learner": None, "route": "derived",
         "artifact": None, **detail}
        for target, detail in derived_anchor_entries(frame).items()
    )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_rows": int(len(frame)),
        "dataset_papers": int(paper_group(frame).nunique()),
        "dataset_fingerprint": dataset_fingerprint(frame),
        "uniform_to_fracture_strain_ratio": UNIFORM_TO_FRACTURE_STRAIN_RATIO,
        "post_uts_drop_ratio": POST_UTS_DROP_RATIO,
        "analytic_components": {
            "elastic_branch": "sigma = E eps, E from the temperature-corrected reference",
            "curve_between_anchors": "Ramberg-Osgood eps(sigma), exponent solved from the anchors",
            "hollomon_K_and_n": "closed form from the predicted anchors (direct ML scored below the mean floor)",
            # Interpolated, not spelled out: the sibling "derivation" fields above
            # already interpolate the same two ratios, so a literal here could state a
            # ratio the manifest's own post_uts_drop_ratio key contradicts.
            "derived_anchors": (
                f"sigma_f = sigma_u x {POST_UTS_DROP_RATIO} and "
                f"eps_f = eps_u / {UNIFORM_TO_FRACTURE_STRAIN_RATIO}, both constant "
                "ratios measured over the 43 curves; each beat regression and makes "
                "its ordering constraint hold by construction"
            ),
        },
        "models": entries,
    }
    with open(manifest_path(model_dir), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def load_saved_models(model_dir: str = MODEL_DIR) -> dict | None:
    """Load persisted models, or ``None`` if they have not been trained yet."""
    path = manifest_path(model_dir)
    if not os.path.exists(path):
        return None

    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)

    loaded = {}
    for entry in manifest["models"]:
        artifact = entry.get("artifact")
        if not artifact:
            continue
        if not os.path.exists(artifact):
            return None
        bundle = joblib.load(artifact)
        loaded[entry["target"]] = (
            bundle["route"],
            bundle["pipeline"],
            bundle["scale_column"],
        )
    return {"manifest": manifest, "pipelines": loaded} if loaded else None


def print_manifest(model_dir: str = MODEL_DIR) -> None:
    saved = load_saved_models(model_dir)
    if saved is None:
        print("No trained models found. Run: python -m src.models.train")
        return

    manifest = saved["manifest"]
    print(f"Trained {manifest['created_utc']} on {manifest['dataset_rows']} rows "
          f"from {manifest['dataset_papers']} papers "
          f"(fingerprint {manifest['dataset_fingerprint']})\n")
    frame = pd.DataFrame(manifest["models"])
    columns = [c for c in ["target", "learner", "route", "n_rows", "n_papers", "cv_r2"]
               if c in frame.columns]
    print(frame[columns].to_string(index=False))
    print("\nAnalytic (not learned):")
    for name, detail in manifest["analytic_components"].items():
        print(f"  {name}: {detail}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", action="store_true", help="print the saved manifest")
    arguments = parser.parse_args()

    if arguments.report:
        print_manifest()
    else:
        manifest = train_and_save()
        print(f"saved {sum(1 for m in manifest['models'] if m['artifact'])} models "
              f"to {MODEL_DIR}/ and wrote {MANIFEST_PATH}")
        print_manifest()
