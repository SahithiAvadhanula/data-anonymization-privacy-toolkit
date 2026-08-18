"""
End-to-end demo: builds a synthetic Adult-dataset-like table, anonymizes it to k=5, and
reports the privacy/utility trade-off -- mirroring the capstone's UCI Adult dataset analysis.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from anonymizer.closeness import check_t_closeness, summarize_t_closeness
from anonymizer.diversity import check_l_diversity, summarize_l_diversity
from anonymizer.generalization import (
    anonymize_to_k,
    equivalence_class_sizes,
    numeric_range_hierarchy,
    prefix_hierarchy,
)
from anonymizer.risk import compare_before_after, information_loss


def build_synthetic_adult_like(n: int = 2000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    genders = rng.choice(["Male", "Female"], size=n)
    ages = rng.integers(18, 75, size=n)
    zip_codes = rng.integers(10000, 10999, size=n).astype(str)
    incomes = rng.choice([">50K", "<=50K"], size=n, p=[0.24, 0.76])
    return pd.DataFrame({"age": ages, "zip_code": zip_codes, "gender": genders, "income": incomes})


def main():
    df = build_synthetic_adult_like()
    quasi_identifiers = ["age", "zip_code", "gender"]
    sensitive_attr = "income"
    k, l, t = 5, 2, 0.3

    hierarchies = {
        "age": numeric_range_hierarchy("age", bin_widths=[5, 10, 20]),
        "zip_code": prefix_hierarchy("zip_code", keep_lengths=[3, 1]),
        "gender": numeric_range_hierarchy("gender", bin_widths=[]),  # no generalization levels
    }

    print("=== BEFORE anonymization ===")
    before_sizes = equivalence_class_sizes(df, quasi_identifiers)
    print(f"equivalence classes: {len(before_sizes)}, smallest class size: {before_sizes.min()}")

    anonymized, levels = anonymize_to_k(df, quasi_identifiers, hierarchies, k=k)

    print(f"\n=== AFTER k-anonymization (k={k}) ===")
    after_sizes = equivalence_class_sizes(anonymized, quasi_identifiers)
    print(f"equivalence classes: {len(after_sizes)}, smallest class size: {after_sizes.min()}")
    print(f"generalization levels used: {levels}")

    div = check_l_diversity(anonymized, quasi_identifiers, sensitive_attr, l=l)
    print(f"\nl-diversity (l={l}):", summarize_l_diversity(div))

    close = check_t_closeness(anonymized, quasi_identifiers, sensitive_attr, t=t)
    print(f"t-closeness (t={t}):", summarize_t_closeness(close))

    risk = compare_before_after(df, anonymized, quasi_identifiers)
    print("\nRe-identification risk (before -> after):")
    print(f"  worst-case risk: {risk['before']['worst_case_risk']:.4f} -> {risk['after']['worst_case_risk']:.4f}")
    print(
        f"  average per-record risk: {risk['before']['average_per_record_risk']:.4f} -> "
        f"{risk['after']['average_per_record_risk']:.4f}"
    )
    reduction_pct = (
        1 - risk["after"]["average_per_record_risk"] / risk["before"]["average_per_record_risk"]
    ) * 100
    print(f"  -> {reduction_pct:.1f}% reduction in average re-identification risk")

    max_levels = {qi: hierarchies[qi].max_level for qi in quasi_identifiers}
    loss = information_loss(levels, max_levels)
    print(f"\nInformation loss (utility trade-off): {loss}")


if __name__ == "__main__":
    main()
