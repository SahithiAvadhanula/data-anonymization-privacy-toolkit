"""
l-diversity: within every k-anonymous equivalence class, the sensitive attribute must take
at least `l` distinct values (distinct l-diversity) -- protects against an attacker who
identifies the group but would otherwise learn the sensitive value with certainty.
"""
import pandas as pd


def check_l_diversity(
    df: pd.DataFrame, quasi_identifiers: list[str], sensitive_attr: str, l: int
) -> pd.DataFrame:
    """Returns one row per equivalence class with its distinct sensitive-value count and a
    pass/fail flag."""
    grouped = df.groupby(quasi_identifiers, dropna=False)[sensitive_attr].nunique()
    result = grouped.rename("distinct_sensitive_values").reset_index()
    result["passes_l_diversity"] = result["distinct_sensitive_values"] >= l
    return result


def summarize_l_diversity(diversity_df: pd.DataFrame) -> dict:
    return {
        "total_groups": len(diversity_df),
        "groups_passing": int(diversity_df["passes_l_diversity"].sum()),
        "groups_failing": int((~diversity_df["passes_l_diversity"]).sum()),
        "worst_case_distinct_values": int(diversity_df["distinct_sensitive_values"].min()),
    }
