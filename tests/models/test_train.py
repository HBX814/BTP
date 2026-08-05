import json
import os

import pytest

from src.models.train import (
    MANIFEST_PATH,
    manifest_path,
    dataset_fingerprint,
    load_saved_models,
    train_and_save,
)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from src.features.targets import build_modeling_table

    directory = str(tmp_path_factory.mktemp("models"))
    frame = build_modeling_table(output_path=None)
    return train_and_save(frame, model_dir=directory), directory, frame


class TestTrainAndSave:
    def test_writes_one_artifact_per_fitted_target(self, trained):
        manifest, directory, _ = trained
        fitted = [m for m in manifest["models"] if m["artifact"]]
        # Three: yield_MPa, uts_MPa, uniform_strain_pct. The other two anchors are
        # derived from these by a constant ratio, so they have no artifact.
        assert len(fitted) == 3
        for entry in fitted:
            assert os.path.exists(entry["artifact"])

    def test_records_the_derived_target_rather_than_omitting_it(self, trained):
        manifest, _, _ = trained
        derived = [m for m in manifest["models"] if m["route"] == "derived"]
        assert len(derived) == 1
        assert derived[0]["target"] == "fracture_strain_pct"
        assert derived[0]["artifact"] is None
        assert "uniform_strain_pct" in derived[0]["derivation"]

    def test_manifest_names_the_learner_and_route_per_target(self, trained):
        manifest, _, _ = trained
        for entry in manifest["models"]:
            assert entry["route"] in {"direct", "indirect", "derived"}
            if entry["route"] != "derived":
                assert entry["learner"]

    def test_manifest_declares_the_analytic_components(self, trained):
        """A reader must be able to tell what is learned from what is physics."""
        manifest, _, _ = trained
        analytic = manifest["analytic_components"]
        assert "elastic_branch" in analytic
        assert "hollomon_K_and_n" in analytic

    def test_manifest_ties_models_to_the_training_data(self, trained):
        manifest, _, frame = trained
        assert manifest["dataset_rows"] == len(frame)
        assert manifest["dataset_fingerprint"] == dataset_fingerprint(frame)


class TestDatasetFingerprint:
    def test_is_stable_for_identical_data(self):
        from src.features.targets import build_modeling_table

        frame = build_modeling_table(output_path=None)
        assert dataset_fingerprint(frame) == dataset_fingerprint(frame.copy())

    def test_changes_when_the_data_changes(self):
        from src.features.targets import build_modeling_table

        frame = build_modeling_table(output_path=None)
        altered = frame.copy()
        altered.loc[altered.index[0], "uts_MPa"] = 12345.0
        assert dataset_fingerprint(frame) != dataset_fingerprint(altered)


class TestLoadSavedModels:
    def test_returns_none_when_nothing_is_trained(self, tmp_path):
        assert load_saved_models(str(tmp_path)) is None

    def test_manifest_path_follows_the_model_directory(self, tmp_path):
        """A hard-coded global path made training into a temp dir clobber the repo."""
        assert manifest_path(str(tmp_path)).startswith(str(tmp_path))

    def test_training_elsewhere_does_not_touch_the_repository_manifest(self, trained):
        _, directory, _ = trained
        assert os.path.exists(manifest_path(directory))
        assert manifest_path(directory) != MANIFEST_PATH

    def test_round_trips_the_repository_models_if_present(self):
        """The committed models/ directory must stay loadable."""
        if not os.path.exists(MANIFEST_PATH):
            pytest.skip("models not trained in this environment")
        saved = load_saved_models()
        assert saved is not None
        assert saved["pipelines"]
        for route, pipeline, _ in saved["pipelines"].values():
            assert route in {"direct", "indirect"}
            assert hasattr(pipeline, "predict")


class TestPredictorUsesSavedModels:
    def test_loads_from_disk_and_matches_a_fresh_fit(self):
        if not os.path.exists(MANIFEST_PATH):
            pytest.skip("models not trained in this environment")

        from src.models.predictor import CurvePredictor

        parameters = dict(
            alloy_family="SS304",
            current_A=150,
            voltage_V=14,
            travel_speed_mm_min=150,
            gas_flow_L_min=12,
            thickness_mm=6,
            n_passes=2,
        )
        loaded = CurvePredictor()
        refitted = CurvePredictor(use_saved=False)

        assert loaded.loaded_from_disk is True
        assert refitted.loaded_from_disk is False

        from_disk = loaded.predict(**parameters).scalars
        fresh = refitted.predict(**parameters).scalars
        for key in ["yield_MPa", "uts_MPa", "uniform_strain_pct", "fracture_MPa"]:
            assert from_disk[key] == pytest.approx(fresh[key])
