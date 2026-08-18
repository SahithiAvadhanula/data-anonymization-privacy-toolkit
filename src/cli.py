"""
Command-line entry point: anonymize any CSV's quasi-identifiers to k-anonymity, check
l-diversity/t-closeness, and write the anonymized output.

Example:
    python src/cli.py --input mydata.csv --quasi-identifiers age,zip_code,gender \
        --sensitive-attr income --k 5 --l 2 --t 0.3 --output mydata_anonymized.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from anonymizer.closeness import check_t_closeness, summarize_t_closeness
from anonymizer.diversity import check_l_diversity, summarize_l_diversity
from anonymizer.generalization import anonymize_to_k, numeric_range_hierarchy, prefix_hierarchy
from anonymizer.risk import compare_before_after


def infer_hierarchy(series: pd.Series, name: str):
    if pd.api.types.is_numeric_dtype(series):
        return numeric_range_hierarchy(name, bin_widths=[5, 10, 20])
    return prefix_hierarchy(name, keep_lengths=[3, 1])


def main():
    parser = argparse.ArgumentParser(description="k-anonymity / l-diversity / t-closeness CLI")
    parser.add_argument("--input", required=True)
    parser.add_argument("--quasi-identifiers", required=True, help="comma-separated column names")
    parser.add_argument("--sensitive-attr", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--l", type=int, default=2)
    parser.add_argument("--t", type=float, default=0.3)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    quasi_identifiers = [c.strip() for c in args.quasi_identifiers.split(",")]

    hierarchies = {qi: infer_hierarchy(df[qi], qi) for qi in quasi_identifiers}

    anonymized, levels = anonymize_to_k(df, quasi_identifiers, hierarchies, k=args.k)

    div = check_l_diversity(anonymized, quasi_identifiers, args.sensitive_attr, l=args.l)
    close = check_t_closeness(anonymized, quasi_identifiers, args.sensitive_attr, t=args.t)
    risk = compare_before_after(df, anonymized, quasi_identifiers)

    print(f"generalization levels: {levels}")
    print(f"l-diversity: {summarize_l_diversity(div)}")
    print(f"t-closeness: {summarize_t_closeness(close)}")
    print(f"risk before -> after: {risk['before']['average_per_record_risk']:.4f} -> "
          f"{risk['after']['average_per_record_risk']:.4f}")

    anonymized.to_csv(args.output, index=False)
    print(f"wrote anonymized data to {args.output}")


if __name__ == "__main__":
    main()
