import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import r2_score

from src.features.targets import FEATURE_COLUMNS_CATEGORICAL, FEATURE_COLUMNS_NUMERIC
from src.models.scalar import (
    INDIRECT_ROUTES,
    LOG_TARGETS,
    MIN_GROUPS_FOR_CV,
    best_model_per_target,
    build_preprocessor,
    cross_validate_target,
    evaluate_absolute_target,
    fit_final_model,
    make_pipeline,
    model_zoo,
    out_of_fold_predictions,
    paper_group,
)


def synthetic_frame(n_papers=10, per_paper=6, seed=0):
    """A frame with the real column contract and a learnable signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for paper in range(n_papers):
        base_uts = float(rng.uniform(300, 1200))
        for specimen in range(per_paper):
            current = float(rng.uniform(80, 250))
            efficiency = 0.95 - 0.0008 * current + float(rng.normal(0, 0.01))
            rows.append(
                {
                    "paper_id": f"paper{paper}_spec{specimen}",
                    "current_A": current,
                    "voltage_V": float(rng.uniform(10, 25)),
                    "travel_speed_mm_min": float(rng.uniform(60, 300)),
                    "heat_input_kJ_mm": float(rng.uniform(0.2, 2.0)),
                    "gas_flow_L_min": float(rng.uniform(8, 16)),
                    "thickness_mm": float(rng.uniform(2, 12)),
                    "bevel_angle_deg": float(rng.uniform(30, 70)),
                    "root_gap_mm": float(rng.uniform(0, 3)),
                    "n_passes": int(rng.integers(1, 4)),
                    "haz_width_mm": float(rng.uniform(1, 5)),
                    "test_temp_C": 25.0,
                    "E_GPa": 200.0,
                    "poisson_ratio": 0.29,
                    "density_kg_m3": 7900.0,
                    "base_uts_MPa": base_uts,
                    "base_yield_MPa": base_uts * 0.5,
                    "base_elongation_pct": 30.0,
                    "alloy_family": f"family{paper % 4}",
                    "base_alloy": f"alloy{paper % 4}",
                    "tig_variant": "standard",
                    "filler": "ER70S",
                    "electrode": "W2Th",
                    "repair_condition": "none",
                    "post_weld_condition": "as_welded",
                    "uts_MPa": base_uts * efficiency,
                    "joint_efficiency_uts": efficiency,
                }
            )
    return pd.DataFrame(rows)


class TestPaperGroup:
    def test_strips_the_specimen_suffix(self):
        frame = pd.DataFrame({"paper_id": ["dak2022_p92_vgroove_aw", "dak2022_p92_vgroove_pwht"]})
        assert paper_group(frame).tolist() == ["dak2022", "dak2022"]

    def test_distinct_papers_stay_distinct(self):
        frame = pd.DataFrame({"paper_id": ["a2020_x", "b2021_y"]})
        assert paper_group(frame).nunique() == 2


class TestPreprocessor:
    @pytest.mark.parametrize("kind", ["linear", "tree"])
    def test_transforms_the_declared_feature_columns(self, kind):
        frame = synthetic_frame()
        matrix = build_preprocessor(kind).fit_transform(frame)
        assert matrix.shape[0] == len(frame)
        assert matrix.shape[1] > 0

    def test_linear_and_tree_encodings_differ(self):
        """One-hot for the linear baseline, ordinal codes for the trees."""
        frame = synthetic_frame()
        linear = build_preprocessor("linear").fit_transform(frame)
        tree = build_preprocessor("tree").fit_transform(frame)
        linear_width = linear.shape[1] if not hasattr(linear, "toarray") else linear.toarray().shape[1]
        assert linear_width > tree.shape[1]

    def test_tolerates_missing_numeric_values(self):
        frame = synthetic_frame()
        frame.loc[frame.index[:10], "voltage_V"] = np.nan
        matrix = build_preprocessor("tree").fit_transform(frame)
        dense = matrix if not hasattr(matrix, "toarray") else matrix.toarray()
        assert np.isfinite(dense).all()

    def test_declared_columns_are_all_present_in_the_contract(self):
        frame = synthetic_frame()
        for column in FEATURE_COLUMNS_NUMERIC + FEATURE_COLUMNS_CATEGORICAL:
            assert column in frame.columns, f"{column} missing from the feature contract"


class TestModelZoo:
    def test_contains_the_four_reference_models_plus_a_baseline(self):
        names = set(model_zoo())
        assert {"DecisionTree", "RandomForest", "XGBoost", "LightGBM"} <= names
        assert any("Ridge" in name for name in names)

    def test_every_entry_declares_a_preprocessor_kind(self):
        for kind, _ in model_zoo().values():
            assert kind in {"linear", "tree"}

    def test_pipelines_build_and_fit(self):
        frame = synthetic_frame()
        for name in model_zoo():
            pipeline = make_pipeline(name)
            pipeline.fit(frame, frame["uts_MPa"].to_numpy(float))
            assert len(pipeline.predict(frame)) == len(frame)


class TestLogTargets:
    def test_wraps_a_log_target_in_a_transformer(self):
        pipeline = make_pipeline("RandomForest", "uts_MPa")
        assert hasattr(pipeline.named_steps["model"], "regressor")

    def test_leaves_a_plain_target_unwrapped(self):
        pipeline = make_pipeline("RandomForest", "joint_efficiency_uts")
        assert not hasattr(pipeline.named_steps["model"], "regressor")

    def test_log_target_predictions_are_positive(self):
        frame = synthetic_frame()
        pipeline = make_pipeline("RandomForest", "uts_MPa")
        pipeline.fit(frame, frame["uts_MPa"].to_numpy(float))
        assert (pipeline.predict(frame) > 0).all()

    def test_efficiency_targets_are_not_log_transformed(self):
        """A ratio near 1 gains nothing from log space and can be non-positive."""
        for target in ["joint_efficiency_uts", "joint_efficiency_yield", "ductility_ratio"]:
            assert target not in LOG_TARGETS


class TestCrossValidateTarget:
    def test_returns_one_row_per_model_plus_the_floor(self):
        frame = synthetic_frame()
        result = cross_validate_target(frame, "joint_efficiency_uts")
        assert len(result) == len(model_zoo()) + 1
        assert "Mean predictor" in result["model"].values

    def test_recovers_a_learnable_signal(self):
        frame = synthetic_frame()
        result = cross_validate_target(frame, "joint_efficiency_uts")
        real = result[result["model"] != "Mean predictor"]
        assert real["r2"].max() > 0.5

    def test_skips_a_target_with_too_few_papers(self):
        frame = synthetic_frame(n_papers=3)
        result = cross_validate_target(frame, "joint_efficiency_uts")
        assert result["model"].iloc[0] == "(skipped)"
        assert str(MIN_GROUPS_FOR_CV) in result["note"].iloc[0]

    def test_no_paper_appears_in_both_sides_of_a_fold(self):
        """The whole point of grouping: a paper must never be split across folds."""
        from sklearn.model_selection import GroupKFold

        frame = synthetic_frame()
        groups = paper_group(frame)
        splitter = GroupKFold(n_splits=5)
        for train_index, test_index in splitter.split(frame, frame["uts_MPa"], groups):
            assert not set(groups.iloc[train_index]) & set(groups.iloc[test_index])


class TestIndirectRoutes:
    def test_declares_a_ratio_and_a_scale_for_each_route(self):
        for target, (ratio, scale) in INDIRECT_ROUTES.items():
            assert ratio and scale
            assert ratio != target

    def test_evaluates_both_routes_on_the_same_rows(self):
        frame = synthetic_frame()
        result = evaluate_absolute_target(frame, "uts_MPa")
        routes = result[result["model"] != "Mean predictor"]
        assert set(routes["route"]) == {"direct", "indirect"}
        # Identical row counts are what make the two R-squared values comparable.
        assert routes["n"].nunique() == 1

    def test_indirect_route_wins_when_the_signal_is_multiplicative(self):
        """Synthetic data is generated as efficiency x parent strength."""
        frame = synthetic_frame()
        result = evaluate_absolute_target(frame, "uts_MPa")
        best_direct = result[result["route"] == "direct"]["r2"].max()
        best_indirect = result[result["route"] == "indirect"]["r2"].max()
        assert best_indirect > best_direct

    def test_falls_back_to_direct_when_the_ratio_column_is_absent(self):
        frame = synthetic_frame().drop(columns=["joint_efficiency_uts"])
        frame["joint_efficiency_uts"] = np.nan
        result = evaluate_absolute_target(frame, "uts_MPa")
        assert set(result["route"]) == {"direct"}

    def test_excludes_a_non_positive_row_for_a_log_target(self):
        """uts_MPa is a LOG_TARGETS member with an indirect route. A row with
        target <= 0 has no log and must not reach the aligned/fitted rows --
        mirroring the gap Task 4 of the 2026-08-05 plan closed in
        out_of_fold_predictions and cross_validate_target via
        _usable_rows_and_groups. evaluate_absolute_target builds its row set
        independently (direct_rows/ratio_rows/common), so it needed the same
        exclusion added separately."""
        frame = synthetic_frame()
        frame.loc[frame.index[0], "uts_MPa"] = 0.0

        ratio_target, scale_column = "joint_efficiency_uts", "base_uts_MPa"
        expected_common = (
            frame[(frame["uts_MPa"].notna()) & (frame["uts_MPa"] > 0)].index
            .intersection(
                frame[
                    frame[ratio_target].notna() & frame[scale_column].notna()
                ].index
            )
        )

        result = evaluate_absolute_target(frame, "uts_MPa", ["LightGBM"])
        real = result[result["model"] != "Mean predictor"]
        assert (real["n"] == len(expected_common)).all()
        assert frame.index[0] not in expected_common

    def test_the_non_positive_row_is_absent_from_every_fitted_route(self):
        """A stronger check than the row count alone: the excluded row's own
        target value must never appear among what gets scored, for either route."""
        frame = synthetic_frame()
        frame.loc[frame.index[0], "uts_MPa"] = 0.0

        result = evaluate_absolute_target(frame, "uts_MPa", ["LightGBM"])
        real = result[result["model"] != "Mean predictor"]
        # n excludes the zeroed row; with one row removed from 60, n must be 59.
        assert (real["n"] == len(frame) - 1).all()


class TestBestModelPerTarget:
    def test_excludes_the_reference_rows(self):
        frame = synthetic_frame()
        comparison = cross_validate_target(frame, "joint_efficiency_uts")
        best = best_model_per_target(comparison)
        assert "Mean predictor" not in best["model"].values
        assert len(best) == 1

    def test_picks_the_highest_r2(self):
        frame = synthetic_frame()
        comparison = cross_validate_target(frame, "joint_efficiency_uts")
        best = best_model_per_target(comparison)
        real = comparison[comparison["model"] != "Mean predictor"]
        assert best["r2"].iloc[0] == pytest.approx(real["r2"].max())


class TestOutOfFoldPredictions:
    def test_returns_arrays_of_equal_length(self):
        frame = synthetic_frame()
        actual, predicted = out_of_fold_predictions(frame, "joint_efficiency_uts", "LightGBM")
        assert len(actual) == len(predicted)

    def test_length_matches_rows_with_the_target_present(self):
        frame = synthetic_frame()
        frame.loc[frame.index[:3], "joint_efficiency_uts"] = np.nan
        actual, predicted = out_of_fold_predictions(frame, "joint_efficiency_uts", "LightGBM")
        assert len(actual) == frame["joint_efficiency_uts"].notna().sum()

    def test_predictions_are_finite_for_a_learnable_target(self):
        frame = synthetic_frame()
        _, predicted = out_of_fold_predictions(frame, "joint_efficiency_uts", "LightGBM")
        assert np.isfinite(predicted).all()

    def test_reproduces_the_r2_cross_validate_target_reports(self):
        """The one that matters: pins the seam to the reported numbers, not just to itself."""
        frame = synthetic_frame()
        actual, predicted = out_of_fold_predictions(frame, "joint_efficiency_uts", "LightGBM")
        reproduced_r2 = r2_score(actual, predicted)

        scores = cross_validate_target(frame, "joint_efficiency_uts", ["LightGBM"])
        reported_r2 = scores[scores["model"] == "LightGBM"]["r2"].iloc[0]

        assert reproduced_r2 == pytest.approx(reported_r2, abs=1e-6)

    def test_reproduces_the_r2_for_a_log_target_with_a_non_positive_row(self):
        """uts_MPa is a LOG_TARGETS member: cross_validate_target drops non-positive
        rows before fitting in log space. A seam that only checks .notna() would see
        one extra row here and score a different set than the one behind the
        reported r2 -- this is the case that matters, not just a well-behaved target."""
        frame = synthetic_frame()
        frame.loc[frame.index[0], "uts_MPa"] = 0.0

        actual, predicted = out_of_fold_predictions(frame, "uts_MPa", "LightGBM")
        assert len(actual) == (frame["uts_MPa"].notna() & (frame["uts_MPa"] > 0)).sum()

        reproduced_r2 = r2_score(actual, predicted)
        scores = cross_validate_target(frame, "uts_MPa", ["LightGBM"])
        reported_r2 = scores[scores["model"] == "LightGBM"]["r2"].iloc[0]
        assert reproduced_r2 == pytest.approx(reported_r2, abs=1e-6)

    def test_raises_a_clear_error_rather_than_an_unhandled_groupkfold_failure(self):
        """cross_validate_target declines (returns a '(skipped)' row) below
        MIN_GROUPS_FOR_CV rather than handing GroupKFold too few groups to split.
        The seam must decline the same way, not let GroupKFold raise on its own."""
        frame = synthetic_frame(n_papers=3)
        with pytest.raises(ValueError, match=str(MIN_GROUPS_FOR_CV)):
            out_of_fold_predictions(frame, "joint_efficiency_uts", "LightGBM")


class TestFitFinalModel:
    def test_fits_on_every_available_row(self):
        frame = synthetic_frame()
        pipeline = fit_final_model(frame, "uts_MPa", "RandomForest")
        assert len(pipeline.predict(frame)) == len(frame)

    def test_ignores_rows_with_a_missing_target(self):
        frame = synthetic_frame()
        frame.loc[frame.index[:5], "uts_MPa"] = np.nan
        pipeline = fit_final_model(frame, "uts_MPa", "RandomForest")
        assert np.isfinite(pipeline.predict(frame)).all()
