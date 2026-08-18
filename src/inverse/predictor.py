"""End-to-end inverse design: target properties in, welding recipes out.

Mirrors ``CurvePredictor``'s shape so the two read as siblings, and holds one rather
than constructing its own -- the dashboard runs both tabs off a single loaded set of
models, and refitting for the inverse tab would double a startup the forward tab has
already paid for.

The judgement this class adds on top of the search is reachability. The optimiser
always returns its best effort, and its best effort for an impossible request is a
recipe that misses by 75 percent while looking exactly like one that succeeds. Asking
Al6061 for 900 MPa has to fail loudly, because a tool that answers it confidently is
worse than no tool at all.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.features.targets import build_modeling_table
from src.inverse.identifiability import identifiability_table
from src.inverse.search import (
    GENERATIONS,
    POPULATION_SIZE,
    REPAIR_CONDITIONS,
    DesignTargets,
    FixedContext,
    RecipeSet,
    search_recipes,
)
from src.inverse.space import build_search_space
from src.models.predictor import CurvePredictor

"""Above this weighted relative miss, the request is reported as outside the
reachable envelope rather than answered.

Set at the scale of the forward models' own held-out error: UTS MAE is 101 MPa
against a corpus whose typical UTS is in the mid hundreds, so roughly a tenth. A
recipe declared reachable is therefore one whose miss is no worse than the noise the
underlying model already carries -- claiming better precision than that would be
claiming precision the forward model does not have.
"""
REACHABLE_PROPERTY_ERROR = 0.12


class InverseDesigner:
    """Searches the forward model for recipes reaching a requested property set."""

    def __init__(
        self,
        forward: Optional[CurvePredictor] = None,
        frame: Optional[pd.DataFrame] = None,
    ):
        self.forward = CurvePredictor() if forward is None else forward
        # Reuse the forward predictor's table when one was not supplied: it has
        # already built it, and building it again re-reads and re-merges the whole
        # dataset for no benefit.
        if frame is not None:
            self.frame = frame
        elif getattr(self.forward, "frame", None) is not None:
            self.frame = self.forward.frame
        else:
            self.frame = build_modeling_table(output_path=None)
        self._identifiability: Optional[pd.DataFrame] = None

    def alloy_families(self) -> list[str]:
        return self.forward.alloy_families()

    def input_options(self) -> dict:
        """Dropdown contents for the dashboard's inverse tab.

        ``repair_condition`` is the schema's R0/R1/R2 rather than the dataset's
        ``none``/R1/R2, because R0 is what the reference architecture calls it and
        what a user expects to pick.
        """
        options = dict(self.forward.input_options())
        options["repair_condition"] = list(REPAIR_CONDITIONS)
        return options

    def identifiability(self) -> pd.DataFrame:
        """Which requested outputs are recoverable, measured once and cached.

        Cached because it runs eight forward sweeps, and the dashboard renders it
        beside every result.
        """
        if self._identifiability is None:
            self._identifiability = identifiability_table(self.forward, self.frame)
        return self._identifiability

    def design(
        self,
        targets: DesignTargets,
        context: FixedContext,
        population_size: int = POPULATION_SIZE,
        generations: int = GENERATIONS,
        seed: int = 42,
        max_recipes: int = 8,
    ) -> RecipeSet:
        """Recipes reaching ``targets`` for the joint described by ``context``."""
        if not targets.specified():
            raise ValueError(
                "no targets specified: give at least one of yield strength, "
                "ultimate strength or elongation"
            )

        space = build_search_space(self.frame, context.alloy_family)
        result = search_recipes(
            self.forward,
            targets,
            context,
            space,
            population_size=population_size,
            generations=generations,
            seed=seed,
            max_recipes=max_recipes,
        )

        best = result.recipes[0]
        result.reachable = bool(best.property_error <= REACHABLE_PROPERTY_ERROR)
        result.verdict = self._verdict(result)

        if space.n_family_rows == 0:
            result.warnings.append(
                f"No {context.alloy_family} rows in the dataset, so the search bounds "
                "are the whole corpus's ranges and these recipes are unanchored to "
                "this alloy."
            )
        elif space.fallbacks:
            result.warnings.append(
                f"No {', '.join(space.fallbacks)} data for {context.alloy_family}; "
                "the corpus-wide range stood in for those, so they are the least "
                "trustworthy numbers on the card."
            )
        if space.single_valued:
            result.warnings.append(
                f"{context.alloy_family} was only ever welded at one value of "
                f"{', '.join(space.single_valued)}, so 'in envelope' there means "
                "'near the single value on record' rather than inside an observed "
                "range."
            )
        if not best.in_envelope:
            result.warnings.append(
                "The best recipe sits outside the settings this alloy family was "
                "observed at, so it is an extrapolation rather than an interpolation."
            )
        return result

    @staticmethod
    def _verdict(result: RecipeSet) -> str:
        """Prose the dashboard prints above the table.

        Always names the achieved values, so an unreachable request tells the user
        what *is* available instead of only that their request failed.
        """
        best = result.recipes[0]
        achieved = (
            f"yield {best.achieved['yield_MPa']:.0f} MPa, "
            f"UTS {best.achieved['uts_MPa']:.0f} MPa, "
            f"elongation {best.achieved['elongation_pct']:.1f} %"
        )
        if result.reachable:
            return (
                f"Reachable. The best recipe misses the requested properties by "
                f"{100 * best.property_error:.1f} % on average and delivers {achieved}. "
                f"{len(result.recipes)} distinct procedures are offered, all inside "
                "the settings this alloy was welded at, chosen for spread across every "
                "candidate the search evaluated rather than from its "
                f"{result.n_pareto}-point Pareto front alone - by the last generation "
                "that front has converged onto one process recipe and understates how "
                "many different procedures reach the target."
            )
        return (
            f"Not reachable for {result.context.alloy_family}. The closest the forward "
            f"model can get is {achieved}, still missing by "
            f"{100 * best.property_error:.1f} % on average. The request is outside what "
            "this alloy family can deliver at any settings the corpus covers - change "
            "the alloy, or relax the target."
        )
