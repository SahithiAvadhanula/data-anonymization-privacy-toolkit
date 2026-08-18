import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from anonymizer.diversity import check_l_diversity
from anonymizer.generalization import (
    anonymize_to_k,
    equivalence_class_sizes,
    numeric_range_hierarchy,
)
from anonymizer.risk import reidentification_risk


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "age": [23, 24, 25, 45, 46, 61, 62, 63, 64, 65],
            "income": [">50K", "<=50K", ">50K", "<=50K", ">50K", "<=50K", ">50K", "<=50K", ">50K", "<=50K"],
        }
    )


def test_equivalence_class_sizes_sum_to_total(sample_df):
    sizes = equivalence_class_sizes(sample_df, ["age"])
    assert sizes.sum() == len(sample_df)


def test_anonymize_to_k_meets_threshold(sample_df):
    hierarchies = {"age": numeric_range_hierarchy("age", bin_widths=[10, 20, 50])}
    anonymized, levels = anonymize_to_k(sample_df, ["age"], hierarchies, k=3)
    sizes = equivalence_class_sizes(anonymized, ["age"])
    assert sizes.min() >= 3
    assert levels["age"] >= 1


def test_risk_decreases_after_generalization(sample_df):
    hierarchies = {"age": numeric_range_hierarchy("age", bin_widths=[10, 20, 50])}
    anonymized, _ = anonymize_to_k(sample_df, ["age"], hierarchies, k=3)

    before = reidentification_risk(sample_df, ["age"])
    after = reidentification_risk(anonymized, ["age"])
    assert after["average_per_record_risk"] < before["average_per_record_risk"]


def test_l_diversity_flags_low_diversity_groups():
    df = pd.DataFrame({"group": ["A", "A", "A", "B", "B", "B"], "sensitive": ["x", "x", "x", "x", "y", "z"]})
    result = check_l_diversity(df, ["group"], "sensitive", l=2)
    group_a = result[result["group"] == "A"].iloc[0]
    group_b = result[result["group"] == "B"].iloc[0]
    assert group_a["passes_l_diversity"] is False  # only 1 distinct value
    assert group_b["passes_l_diversity"] is True  # 3 distinct values
