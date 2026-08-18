"""
Generalization hierarchies and a simple greedy search for k-anonymity.

For each quasi-identifier we define a hierarchy of increasingly coarse generalizations
(e.g. exact age -> 5-year band -> 10-year band -> decade -> '*'). We walk up the hierarchy,
one column at a time, choosing the column that currently contributes most to small
equivalence classes, until every group meets the k threshold.
"""
from dataclasses import dataclass, field
from typing import Callable

import pandas as pd


@dataclass
class GeneralizationHierarchy:
    """A named sequence of generalization functions, from most-precise (index 0) to least."""
    name: str
    levels: list[Callable[[pd.Series], pd.Series]] = field(default_factory=list)

    def apply(self, series: pd.Series, level: int) -> pd.Series:
        if level == 0:
            return series
        return self.levels[level - 1](series)

    @property
    def max_level(self) -> int:
        return len(self.levels)


def numeric_range_hierarchy(name: str, bin_widths: list[int]) -> GeneralizationHierarchy:
    """Builds a hierarchy for a numeric column: successive levels bin into wider ranges."""
    def make_binner(width: int):
        def binner(series: pd.Series) -> pd.Series:
            lower = (series // width) * width
            upper = lower + width - 1
            return lower.astype(str) + "-" + upper.astype(str)
        return binner

    return GeneralizationHierarchy(name=name, levels=[make_binner(w) for w in bin_widths])


def prefix_hierarchy(name: str, keep_lengths: list[int]) -> GeneralizationHierarchy:
    """Builds a hierarchy for a string column (e.g. ZIP code) that keeps a shrinking prefix,
    e.g. keep_lengths=[3, 1] on '02139' -> '021**' -> '0****'."""
    def make_truncator(keep: int):
        def truncator(series: pd.Series) -> pd.Series:
            return series.astype(str).str.slice(0, keep) + "*" * (series.astype(str).str.len().max() - keep)
        return truncator

    return GeneralizationHierarchy(name=name, levels=[make_truncator(k) for k in keep_lengths])


def suppress_hierarchy(name: str) -> GeneralizationHierarchy:
    """A single-level hierarchy that fully suppresses a column to '*' -- used as a last resort."""
    return GeneralizationHierarchy(name=name, levels=[lambda s: pd.Series(["*"] * len(s), index=s.index)])


def equivalence_class_sizes(df: pd.DataFrame, quasi_identifiers: list[str]) -> pd.Series:
    return df.groupby(quasi_identifiers, dropna=False).size()


def anonymize_to_k(
    df: pd.DataFrame,
    quasi_identifiers: list[str],
    hierarchies: dict[str, GeneralizationHierarchy],
    k: int,
    max_iterations: int = 50,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Greedily generalizes quasi-identifiers, one level at a time, until every equivalence
    class has >= k records. Returns the generalized dataframe and the generalization level
    used per column (useful for computing information loss).
    """
    working = df.copy()
    levels = {qi: 0 for qi in quasi_identifiers}

    for _ in range(max_iterations):
        sizes = equivalence_class_sizes(working, quasi_identifiers)
        if sizes.min() >= k:
            break

        # generalize the quasi-identifier with the most remaining hierarchy headroom
        candidates = [qi for qi in quasi_identifiers if levels[qi] < hierarchies[qi].max_level]
        if not candidates:
            break  # fully generalized and still can't meet k -- caller should suppress or accept

        qi_to_generalize = max(candidates, key=lambda qi: hierarchies[qi].max_level - levels[qi])
        levels[qi_to_generalize] += 1
        working[qi_to_generalize] = hierarchies[qi_to_generalize].apply(
            df[qi_to_generalize], levels[qi_to_generalize]
        )

    return working, levels
