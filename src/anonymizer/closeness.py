"""
t-closeness: the distribution of the sensitive attribute within each equivalence class must
be "close" (distance <= t) to the distribution in the overall dataset -- protects against
skewness/similarity attacks that l-diversity alone misses (e.g. a group that's diverse but
still skewed toward a sensitive value).

Uses total variation distance for categorical sensitive attributes and Earth Mover's Distance
(via scipy.stats.wasserstein_distance) for numeric ones.
"""
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def _total_variation_distance(p: pd.Series, q: pd.Series) -> float:
    """TVD between two categorical distributions, aligned on the union of their categories."""
    categories = sorted(set(p.index) | set(q.index))
    p_aligned = p.reindex(categories, fill_value=0.0)
    q_aligned = q.reindex(categories, fill_value=0.0)
    return 0.5 * float((p_aligned - q_aligned).abs().sum())


def check_t_closeness(
    df: pd.DataFrame, quasi_identifiers: list[str], sensitive_attr: str, t: float
) -> pd.DataFrame:
    is_numeric = pd.api.types.is_numeric_dtype(df[sensitive_attr])
    overall_dist = df[sensitive_attr].value_counts(normalize=True)
    overall_values = df[sensitive_attr].to_numpy()

    rows = []
    for keys, group in df.groupby(quasi_identifiers, dropna=False):
        if is_numeric:
            distance = wasserstein_distance(group[sensitive_attr].to_numpy(), overall_values)
        else:
            group_dist = group[sensitive_attr].value_counts(normalize=True)
            distance = _total_variation_distance(group_dist, overall_dist)

        key_dict = dict(zip(quasi_identifiers, keys if isinstance(keys, tuple) else (keys,)))
        rows.append({**key_dict, "distance": distance, "passes_t_closeness": distance <= t})

    return pd.DataFrame(rows)


def summarize_t_closeness(closeness_df: pd.DataFrame) -> dict:
    return {
        "total_groups": len(closeness_df),
        "groups_passing": int(closeness_df["passes_t_closeness"].sum()),
        "groups_failing": int((~closeness_df["passes_t_closeness"]).sum()),
        "max_distance": float(closeness_df["distance"].max()),
    }
