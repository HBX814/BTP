"""The search space is derived from the data, so it is tested as a derivation.

Asserting specific bounds would freeze today's dataset into the test suite. What
must hold whatever the data says is that the space contains what was observed, stays
inside physical limits, and never collapses to a point.
"""

import pytest

from src.features.targets import build_modeling_table
from src.inverse.space import (
    ENVELOPE_WIDENING,
    GLOBAL_LIMITS,
    SEARCHED_PARAMETERS,
    build_search_space,
    envelope_distance,
)


@pytest.fixture(scope="module")
def frame():
    return build_modeling_table(output_path=None)


class TestBounds:
    def test_every_searched_parameter_gets_bounds(self, frame):
        space = build_search_space(frame, "SS304")
        assert set(space.bounds) == set(SEARCHED_PARAMETERS)

    def test_bounds_never_collapse_to_a_point(self, frame):
        """A family that used one current everywhere still needs room to search."""
        for family in frame["alloy_family"].dropna().unique():
            space = build_search_space(frame, family)
            for name, (low, high) in space.bounds.items():
                assert high > low, f"{family}/{name} collapsed to {low}"

    def test_bounds_stay_inside_the_physical_limits(self, frame):
        for family in frame["alloy_family"].dropna().unique():
            space = build_search_space(frame, family)
            for name, (low, high) in space.bounds.items():
                limit_low, limit_high = GLOBAL_LIMITS[name]
                assert low >= limit_low - 1e-9
                assert high <= limit_high + 1e-9

    def test_bounds_contain_what_that_family_actually_used(self, frame):
        """The observed recipe must be reachable by the search that claims to cover it."""
        family = "SS304"
        space = build_search_space(frame, family)
        rows = frame[frame["alloy_family"] == family]
        for name in SEARCHED_PARAMETERS:
            observed = rows[name].dropna()
            if observed.empty:
                continue
            low, high = space.bounds[name]
            assert low <= observed.min() + 1e-9
            assert high >= observed.max() - 1e-9

    def test_an_unknown_family_falls_back_to_the_global_range(self, frame):
        space = build_search_space(frame, "not_a_real_alloy")
        assert space.n_family_rows == 0
        assert set(space.fallbacks) == set(SEARCHED_PARAMETERS)
        assert space.bounds["current_A"][1] > space.bounds["current_A"][0]


class TestFillers:
    def test_fillers_are_the_ones_observed_with_that_family(self, frame):
        space = build_search_space(frame, "SS304")
        observed = set(
            frame[frame["alloy_family"] == "SS304"]["filler"].dropna().astype(str)
        )
        assert set(space.fillers) == observed

    def test_a_family_with_no_filler_data_falls_back_to_every_filler(self, frame):
        space = build_search_space(frame, "not_a_real_alloy")
        assert set(space.fillers) == set(frame["filler"].dropna().astype(str))

    def test_the_filler_list_is_never_empty(self, frame):
        for family in frame["alloy_family"].dropna().unique():
            assert build_search_space(frame, family).fillers


class TestEnvelopeDistance:
    def test_a_point_inside_the_envelope_scores_zero(self, frame):
        space = build_search_space(frame, "SS304")
        inside = {name: sum(space.envelope[name]) / 2.0 for name in SEARCHED_PARAMETERS}
        assert envelope_distance(space, inside) == pytest.approx(0.0)

    def test_leaving_the_envelope_costs_more_the_further_out_you_go(self, frame):
        space = build_search_space(frame, "SS304")
        inside = {name: sum(space.envelope[name]) / 2.0 for name in SEARCHED_PARAMETERS}
        near = dict(inside, current_A=space.envelope["current_A"][1] + 5.0)
        far = dict(inside, current_A=space.envelope["current_A"][1] + 50.0)
        assert 0.0 < envelope_distance(space, near) < envelope_distance(space, far)

    def test_the_widening_is_what_puts_the_bounds_outside_the_envelope(self, frame):
        space = build_search_space(frame, "SS304")
        wider = build_search_space(frame, "SS304", widening=ENVELOPE_WIDENING * 2)
        assert wider.bounds["current_A"][1] > space.bounds["current_A"][1]
        assert wider.envelope == space.envelope
