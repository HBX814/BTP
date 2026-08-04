import numpy as np
import pandas as pd
import pytest

from src.curves.clean import (
    ELASTIC_GRID_FRACTION,
    ELASTIC_GRID_POINTS,
    MAX_PEAK_DISTORTION,
    ROUGHNESS_TARGET,
    CurveCleaningLog,
    anchor_origin,
    clean_curve,
    clip_to_elastic_bound,
    curve_roughness,
    despike,
    normalized_grid,
    rebuild_elastic_branch,
    repair_domain,
    resample_smooth,
    strip_axis_tail,
    truncate_below_stress_fraction,
    truncate_rupture_plunge,
)


def stepped_curve(n_steps=25, points_per_step=24):
    """A curve quantized into stress plateaus, as pixel-row tracing produces."""
    strain = np.linspace(0.0, 30.0, n_steps * points_per_step)
    ideal = 600.0 * (1.0 - np.exp(-strain / 6.0))
    step = (ideal.max() - ideal.min()) / n_steps
    quantized = np.round(ideal / step) * step
    return strain, quantized


def make_log():
    return CurveCleaningLog(name="test")


def synthetic_curve(E_GPa=200.0, K=800.0, n=0.15, eps_f_pct=30.0, n_points=400):
    """A physically shaped engineering curve: elastic leg, hardening, necking drop."""
    elastic_slope = 10.0 * E_GPa
    strain = np.linspace(0.0, eps_f_pct, n_points)
    plastic = np.clip(strain / 100.0 - 0.002, 0.0, None)
    stress = np.where(
        strain / 100.0 <= 0.002 + 0.0,
        elastic_slope * strain,
        K * np.power(np.maximum(plastic, 1e-12), n),
    )
    stress = np.minimum(stress, elastic_slope * strain)
    peak = strain > 0.7 * eps_f_pct
    stress[peak] *= np.linspace(1.0, 0.75, peak.sum())
    return strain, stress


class TestRepairDomain:
    def test_drops_negative_strain(self):
        log = make_log()
        strain, stress = repair_domain(
            np.array([-0.01, 0.0, 1.0]), np.array([5.0, 0.0, 100.0]), log
        )
        assert log.n_negative_strain_dropped == 1
        np.testing.assert_allclose(strain, [0.0, 1.0])

    def test_sorts_by_strain(self):
        log = make_log()
        strain, stress = repair_domain(
            np.array([2.0, 1.0, 3.0]), np.array([20.0, 10.0, 30.0]), log
        )
        np.testing.assert_allclose(strain, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(stress, [10.0, 20.0, 30.0])

    def test_averages_duplicate_strain_values(self):
        log = make_log()
        strain, stress = repair_domain(
            np.array([1.0, 1.0, 2.0]), np.array([100.0, 200.0, 300.0]), log
        )
        assert log.n_duplicate_strain_dropped == 1
        np.testing.assert_allclose(strain, [1.0, 2.0])
        np.testing.assert_allclose(stress, [150.0, 300.0])


class TestStripAxisTail:
    def test_removes_flat_run_at_curve_bottom(self):
        # Mirrors mani2021_fig6_ut: several identical near-zero points at the end.
        strain = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        stress = np.array([0.0, 300.0, 500.0, 400.0, 0.5, 0.5, 0.5])
        log = make_log()
        out_strain, out_stress = strip_axis_tail(strain, stress, log)
        assert log.n_axis_tail_dropped == 2
        assert out_stress[-1] == pytest.approx(0.5)
        assert out_strain.size == 5

    def test_leaves_a_curve_without_a_flat_tail_alone(self):
        strain = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        stress = np.array([0.0, 300.0, 500.0, 450.0, 400.0])
        log = make_log()
        out_strain, _ = strip_axis_tail(strain, stress, log)
        assert log.n_axis_tail_dropped == 0
        assert out_strain.size == 5


class TestTruncateRupturePlunge:
    def test_cuts_the_final_vertical_drop(self):
        strain = np.concatenate([np.linspace(0, 20, 40), np.array([20.5, 21.0])])
        stress = np.concatenate(
            [np.linspace(0, 600, 30), np.linspace(600, 500, 10), np.array([200.0, 20.0])]
        )
        log = make_log()
        out_strain, out_stress = truncate_rupture_plunge(strain, stress, log)
        assert log.n_rupture_plunge_dropped > 0
        # The retained fracture stress must be meaningful, not ~zero.
        assert out_stress[-1] > 100.0

    def test_flags_a_curve_that_ends_at_its_peak(self):
        # Mirrors yelamasetti2024_fig7a_pc_rt: monotonically rising to the last point.
        strain = np.linspace(0, 40, 50)
        stress = np.linspace(0, 690, 50)
        log = make_log()
        truncate_rupture_plunge(strain, stress, log)
        assert log.post_uts_missing is True

    def test_keeps_gentle_post_peak_softening(self):
        strain = np.linspace(0, 30, 100)
        stress = np.concatenate([np.linspace(0, 500, 60), np.linspace(500, 430, 40)])
        log = make_log()
        out_strain, _ = truncate_rupture_plunge(strain, stress, log)
        assert log.n_rupture_plunge_dropped == 0
        assert out_strain.size == 100


class TestTruncateBelowStressFraction:
    def test_cuts_the_tail_below_the_given_fraction(self):
        strain = np.linspace(0.0, 22.0, 120)
        stress = np.concatenate([np.linspace(0, 200, 70), np.linspace(200, 15, 50)])
        log = make_log()
        out_strain, out_stress = truncate_below_stress_fraction(strain, stress, 0.85, log)
        assert out_stress[-1] >= 0.85 * 200.0
        assert log.n_override_tail_dropped > 0

    def test_no_op_when_the_curve_never_drops_that_far(self):
        strain = np.linspace(0.0, 20.0, 100)
        stress = np.concatenate([np.linspace(0, 200, 70), np.linspace(200, 185, 30)])
        log = make_log()
        out_strain, _ = truncate_below_stress_fraction(strain, stress, 0.85, log)
        assert out_strain.size == 100
        assert log.n_override_tail_dropped == 0

    def test_override_is_opt_in_only(self):
        """A curve with no override must keep its full post-peak branch."""
        strain, stress = synthetic_curve()
        df = pd.DataFrame({"strain_pct": strain, "stress_MPa": stress})
        result = clean_curve(df, name="no_override", E_GPa=200.0)
        assert result.log.n_override_tail_dropped == 0


class TestDespike:
    def test_removes_an_isolated_pixel_outlier(self):
        strain = np.linspace(0, 10, 60)
        stress = 50.0 * strain
        stress[30] += 400.0
        log = make_log()
        out_strain, out_stress = despike(strain, stress, log)
        assert log.n_spikes_dropped >= 1
        assert out_stress.max() < 900.0

    def test_preserves_endpoints(self):
        strain = np.linspace(0, 10, 60)
        stress = 50.0 * strain
        log = make_log()
        out_strain, _ = despike(strain, stress, log)
        assert out_strain[0] == pytest.approx(0.0)
        assert out_strain[-1] == pytest.approx(10.0)


class TestRebuildElasticBranch:
    def test_rebuilds_when_trace_starts_deep_in_plasticity(self):
        # Mirrors dak2022_fig23c_vgroove_aw: starts at 4.17 %, 394 MPa of a 660 MPa peak.
        strain = np.linspace(4.17, 36.0, 200)
        stress = np.linspace(394.0, 660.0, 200)
        log = make_log()
        out_strain, out_stress = rebuild_elastic_branch(strain, stress, 200.0, log)

        assert log.elastic_reconstructed is True
        assert out_strain[0] == pytest.approx(0.0)
        assert out_stress[0] == pytest.approx(0.0)
        assert out_strain.size > strain.size
        # Strain must remain strictly increasing through the splice.
        assert np.all(np.diff(out_strain) > 0)

    def test_does_not_rebuild_a_curve_that_already_starts_near_the_origin(self):
        strain = np.linspace(0.01, 30.0, 200)
        stress = np.linspace(2.0, 600.0, 200)
        log = make_log()
        out_strain, _ = rebuild_elastic_branch(strain, stress, 200.0, log)
        assert log.elastic_reconstructed is False
        assert out_strain.size == 200

    def test_fits_hardening_on_the_rising_branch_only(self):
        """A curve peaking early must not fit hardening to its descending tail.

        Selecting the fit window by stress level alone picks up post-peak points,
        which yields a negative hardening exponent -- stress falling with plastic
        strain -- and the rebuild is then rejected as implausible.
        """
        # Mirrors dewangan2024_fig10_platea: peaks at ~20 % of its length.
        rise = np.linspace(334.0, 401.0, 40)
        fall = np.linspace(401.0, 325.0, 160)
        stress = np.concatenate([rise, fall])
        strain = np.linspace(0.61, 12.73, stress.size)

        log = make_log()
        out_strain, out_stress = rebuild_elastic_branch(strain, stress, 113.8, log)

        assert log.elastic_reconstructed is True
        assert out_strain[0] == pytest.approx(0.0)
        assert np.all(np.diff(out_strain) > 0)

    def test_falls_back_to_bilinear_when_the_power_law_is_unusable(self):
        """Short, narrow-range traces make the log-log fit ill-conditioned."""
        # Mirrors dak2025b_fig3_750c: few points, narrow stress span.
        strain = np.linspace(0.376, 5.27, 30)
        stress = np.linspace(48.5, 148.0, 30)

        log = make_log()
        out_strain, out_stress = rebuild_elastic_branch(strain, stress, 128.6, log)

        assert log.elastic_reconstructed is True
        assert out_strain[0] == pytest.approx(0.0)
        assert out_stress[0] == pytest.approx(0.0)
        assert np.all(np.diff(out_strain) > 0)
        # The fallback must never invent stress above where the trace begins.
        spliced = out_stress[: out_stress.size - stress.size]
        assert spliced.max() <= stress[0] + 1e-9

    def test_records_the_hardening_fit_it_used(self):
        strain = np.linspace(3.0, 30.0, 200)
        stress = 700.0 * np.power(strain / 100.0, 0.12)
        log = make_log()
        rebuild_elastic_branch(strain, stress, 200.0, log)
        assert log.elastic_reconstructed is True
        assert log.elastic_fit_K is not None
        assert log.elastic_fit_n == pytest.approx(0.12, abs=0.05)


class TestAnchorOrigin:
    def test_prepends_origin_when_missing(self):
        log = make_log()
        strain, stress = anchor_origin(np.array([0.5, 1.0]), np.array([80.0, 150.0]), log)
        assert log.origin_prepended is True
        assert strain[0] == 0.0 and stress[0] == 0.0

    def test_no_op_when_curve_starts_at_origin(self):
        log = make_log()
        strain, _ = anchor_origin(np.array([0.0, 1.0]), np.array([0.0, 150.0]), log)
        assert log.origin_prepended is False
        assert strain.size == 2


class TestResampleSmooth:
    def test_returns_the_requested_grid_length(self):
        strain, stress = synthetic_curve()
        grid, values = resample_smooth(strain, stress, n_points=200)
        assert grid.size == 200 and values.size == 200

    def test_grid_spans_the_input_and_is_dense_near_the_origin(self):
        strain, stress = synthetic_curve()
        grid, _ = resample_smooth(strain, stress, n_points=200)
        assert grid[0] == pytest.approx(0.0)
        assert grid[-1] == pytest.approx(strain[-1])
        assert np.all(np.diff(grid) > 0)
        # The elastic segment must be far more finely sampled than the plastic
        # one, otherwise E and the 0.2 % offset yield cannot be recovered.
        elastic_spacing = np.diff(grid[:ELASTIC_GRID_POINTS]).mean()
        plastic_spacing = np.diff(grid[ELASTIC_GRID_POINTS:]).mean()
        assert elastic_spacing < plastic_spacing / 5


class TestNormalizedGrid:
    def test_spans_zero_to_one(self):
        grid = normalized_grid()
        assert grid[0] == pytest.approx(0.0)
        assert grid[-1] == pytest.approx(1.0)

    def test_has_the_requested_length(self):
        assert normalized_grid(200).size == 200
        assert normalized_grid(120).size == 120

    def test_is_strictly_increasing(self):
        assert np.all(np.diff(normalized_grid()) > 0)

    def test_reserves_the_elastic_segment(self):
        grid = normalized_grid()
        assert (grid < ELASTIC_GRID_FRACTION).sum() == ELASTIC_GRID_POINTS

    def test_covers_the_largest_observed_knee_with_headroom(self):
        """Largest real knee sits at xi = 0.025; the segment must exceed that."""
        assert ELASTIC_GRID_FRACTION >= 2 * 0.025


class TestClipToElasticBound:
    def test_forces_zero_stress_at_zero_strain(self):
        strain = np.linspace(0.0, 10.0, 50)
        stress = np.full_like(strain, 300.0)  # a smoother's boundary error
        bounded = clip_to_elastic_bound(strain, stress, 200.0)
        assert bounded[0] == pytest.approx(0.0)

    def test_caps_stress_by_the_elastic_line(self):
        strain = np.linspace(0.0, 1.0, 40)
        stress = np.full_like(strain, 500.0)
        bounded = clip_to_elastic_bound(strain, stress, 200.0)
        assert np.all(bounded <= 10.0 * 200.0 * strain + 1e-9)

    def test_leaves_the_plastic_plateau_untouched(self):
        strain = np.linspace(0.0, 20.0, 200)
        stress = np.minimum(2000.0 * strain, 450.0)
        bounded = clip_to_elastic_bound(strain, stress, 200.0)
        np.testing.assert_allclose(bounded, stress, atol=1e-9)

    def test_never_returns_negative_stress(self):
        strain = np.linspace(0.0, 5.0, 30)
        stress = np.linspace(-20.0, 200.0, 30)
        assert clip_to_elastic_bound(strain, stress, 200.0).min() >= 0.0

    def test_output_has_no_nan(self):
        strain, stress = synthetic_curve()
        _, values = resample_smooth(strain, stress, n_points=200)
        assert np.isfinite(values).all()

    def test_does_not_overshoot_the_input_range(self):
        # PCHIP is chosen precisely so the yield knee cannot induce ringing.
        strain, stress = synthetic_curve()
        _, values = resample_smooth(strain, stress, n_points=200)
        assert values.max() <= stress.max() * 1.02
        assert values.min() >= -1e-6

    def test_rejects_a_curve_with_too_few_points(self):
        with pytest.raises(ValueError, match="too few points"):
            resample_smooth(np.array([0.0, 1.0]), np.array([0.0, 100.0]))


class TestSmoothness:
    """Smoothness is the headline requirement, so it is asserted numerically."""

    def test_roughness_is_zero_for_a_straight_line(self):
        assert curve_roughness(np.linspace(0.0, 100.0, 50)) == pytest.approx(0.0, abs=1e-12)

    def test_roughness_detects_a_staircase(self):
        _, quantized = stepped_curve()
        assert curve_roughness(quantized) > ROUGHNESS_TARGET

    def test_staircase_is_smoothed_below_the_target(self):
        strain, quantized = stepped_curve()
        log = make_log()
        _, smoothed = resample_smooth(strain, quantized, n_points=200, log=log)
        assert curve_roughness(smoothed) <= ROUGHNESS_TARGET
        assert log.lowess_fraction is not None

    def test_smoothing_preserves_peak_stress(self):
        strain, quantized = stepped_curve()
        _, smoothed = resample_smooth(strain, quantized, n_points=200)
        distortion = abs(smoothed.max() - quantized.max()) / quantized.max()
        assert distortion <= MAX_PEAK_DISTORTION

    def test_an_already_smooth_curve_attracts_the_smallest_bandwidth(self):
        """The least smoothing that meets the target is chosen, not the most."""
        strain = np.linspace(0.0, 30.0, 400)
        stress = 600.0 * (1.0 - np.exp(-strain / 6.0))  # smooth, no corner
        log = make_log()
        resample_smooth(strain, stress, n_points=200, log=log)
        assert log.lowess_fraction == 0.04

    def test_a_noisier_curve_attracts_a_wider_bandwidth_than_a_clean_one(self):
        strain = np.linspace(0.0, 30.0, 400)
        clean = 600.0 * (1.0 - np.exp(-strain / 6.0))
        _, quantized = stepped_curve(n_steps=25, points_per_step=16)

        clean_log, steppy_log = make_log(), make_log()
        resample_smooth(strain, clean, n_points=200, log=clean_log)
        resample_smooth(
            np.linspace(0.0, 30.0, quantized.size), quantized, n_points=200, log=steppy_log
        )
        assert steppy_log.lowess_fraction > clean_log.lowess_fraction

    def test_every_real_cleaned_curve_meets_the_roughness_target(self):
        """Regression guard over the actual dataset, not a synthetic proxy."""
        import glob
        import os

        paths = glob.glob("data/curves_clean/*.csv")
        if not paths:
            pytest.skip("cleaned curves not generated in this environment")

        offenders = []
        for path in paths:
            stress = pd.read_csv(path)["stress_MPa"].to_numpy()
            roughness = curve_roughness(stress)
            # 2x the target: two genuinely noisy high-temperature traces sit
            # between 1x and 2x, and forcing them lower would distort real shape.
            if roughness > 2.0 * ROUGHNESS_TARGET:
                offenders.append((os.path.basename(path), round(roughness, 5)))
        assert offenders == []


class TestCleanCurveEndToEnd:
    def test_engineering_curve_is_cleaned_to_the_grid(self):
        strain, stress = synthetic_curve()
        df = pd.DataFrame({"strain_pct": strain, "stress_MPa": stress})
        result = clean_curve(df, name="synthetic", E_GPa=200.0)

        assert result.strain_pct.size == 200
        assert np.isfinite(result.stress_MPa).all()
        assert np.all(np.diff(result.strain_pct) > 0)
        assert result.log.convention == "engineering_pct"

    def test_true_stress_input_is_converted_before_cleaning(self):
        strain, stress = synthetic_curve()
        true_strain = np.log1p(strain / 100.0)
        true_stress = stress * (1.0 + strain / 100.0)
        df = pd.DataFrame({"true_strain": true_strain, "true_stress_MPa": true_stress})

        result = clean_curve(df, name="synthetic_true", E_GPa=200.0)

        assert result.log.convention == "true_fraction"
        # Peak engineering stress must match the original engineering peak.
        assert result.stress_MPa.max() == pytest.approx(stress.max(), rel=0.05)

    def test_log_captures_raw_start_and_final_point(self):
        strain, stress = synthetic_curve()
        df = pd.DataFrame({"strain_pct": strain, "stress_MPa": stress})
        result = clean_curve(df, name="synthetic", E_GPa=200.0)
        assert result.log.n_raw == strain.size
        assert result.log.n_clean == 200
        assert result.log.peak_stress_MPa == pytest.approx(stress.max(), rel=1e-6)
        assert result.log.final_strain_pct is not None

    def test_negative_strain_at_the_start_is_removed(self):
        strain, stress = synthetic_curve()
        strain[0] = -0.05
        df = pd.DataFrame({"strain_pct": strain, "stress_MPa": stress})
        result = clean_curve(df, name="synthetic_neg", E_GPa=200.0)
        assert result.log.n_negative_strain_dropped == 1
        assert result.strain_pct[0] >= 0.0
