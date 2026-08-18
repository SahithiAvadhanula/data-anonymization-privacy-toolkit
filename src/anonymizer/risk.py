"""
Re-identification risk and utility (information loss) scoring, so privacy gains can be
measured and weighed against analytical usefulness rather than assumed.
"""
import pandas as pd

from .generalization import equivalence_class_sizes


def reidentification_risk(df: pd.DataFrame, quasi_identifiers: list[str]) -> dict:
    """A simple, standard risk model: an attacker who knows a target's quasi-identifiers can
    narrow them down to 1/class_size within that equivalence class. We report the average and
    worst-case (smallest class) risk.
    """
    sizes = equivalence_class_sizes(df, quasi_identifiers)
    per_record_risk = (1 / sizes).reindex(sizes.index)

    # weight average risk by class size so it reflects risk per *record*, not per *class*
    weighted_avg_risk = (per_record_risk * sizes).sum() / sizes.sum()

    return {
        "num_equivalence_classes": len(sizes),
        "smallest_class_size": int(sizes.min()),
        "average_per_record_risk": float(weighted_avg_risk),
        "worst_case_risk": float(1 / sizes.min()),
    }


def information_loss(levels: dict[str, int], max_levels: dict[str, int]) -> dict:
    """Reports how far each quasi-identifier was generalized, as a fraction of its maximum
    possible generalization -- a simple, interpretable utility-loss proxy."""
    per_column = {
        qi: (levels[qi] / max_levels[qi] if max_levels[qi] > 0 else 0.0) for qi in levels
    }
    overall = sum(per_column.values()) / len(per_column) if per_column else 0.0
    return {"per_column_loss": per_column, "overall_loss": overall}


def compare_before_after(
    raw_df: pd.DataFrame,
    anonymized_df: pd.DataFrame,
    quasi_identifiers: list[str],
) -> dict:
    return {
        "before": reidentification_risk(raw_df, quasi_identifiers),
        "after": reidentification_risk(anonymized_df, quasi_identifiers),
    }
