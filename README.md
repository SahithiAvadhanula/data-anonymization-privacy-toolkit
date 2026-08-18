# Data Anonymization & Privacy Risk Toolkit (k-Anonymity, l-Diversity, t-Closeness)

A reusable Python library and CLI for anonymizing structured datasets and measuring
re-identification risk before and after anonymization — an engineering-grade implementation
of the k-anonymity / l-diversity / t-closeness privacy models, built to be plugged into any
data pipeline as a governance/compliance step (GDPR-style data minimization).

This generalizes a capstone research project (Enhancing Internet Privacy, Wright State
University) that used the ARX tool against the UCI Adult dataset, re-implemented here as a
standalone, testable, importable library rather than a one-off notebook — reducing
re-identification risk while quantifying the privacy/utility trade-off.

## What it does

1. **Generalization** — reduces the precision of quasi-identifiers (e.g. exact age → 10-year
   age band, full ZIP → 3-digit prefix) until every group of records sharing the same
   quasi-identifiers has at least `k` members (**k-anonymity**).
2. **l-Diversity check** — verifies each k-anonymous group has at least `l` distinct values
   for the sensitive attribute, so an attacker who identifies the group still can't infer the
   sensitive value.
3. **t-Closeness check** — measures how far the sensitive-attribute distribution within each
   group is from the overall dataset distribution (Earth Mover's Distance for numeric, total
   variation distance for categorical), flagging groups that leak more than `t`.
4. **Risk scoring** — computes a re-identification risk score (based on equivalence-class
   size) for the raw vs. anonymized dataset, so you can quantify the improvement.
5. **Utility scoring** — reports information loss (generalization height) so privacy gains
   can be weighed against analytical utility, not applied blindly.

## Repo layout

```
src/
  anonymizer/
    __init__.py
    generalization.py     # quasi-identifier generalization hierarchies + k-anonymity search
    diversity.py           # l-diversity check
    closeness.py            # t-closeness check (EMD / total variation distance)
    risk.py                  # re-identification risk & utility scoring
  cli.py                     # command-line entry point
  demo.py                     # runs the full pipeline against a synthetic Adult-like dataset
tests/
  test_anonymizer.py
requirements.txt
```

## Running the demo

```bash
pip install -r requirements.txt
python src/demo.py
```

Output includes a before/after comparison table showing:
- re-identification risk (average and worst-case equivalence class size)
- l-diversity and t-closeness pass/fail per group
- information loss introduced by generalization

## Using it as a CLI on your own CSV

```bash
python src/cli.py \
  --input mydata.csv \
  --quasi-identifiers age,zip_code,gender \
  --sensitive-attr income \
  --k 5 --l 2 --t 0.3 \
  --output mydata_anonymized.csv
```

## Tech
Python, pandas, NumPy, SciPy (Earth Mover's Distance), pytest
