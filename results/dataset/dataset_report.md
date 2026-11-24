# Dataset build report (scripts/build_dataset.py)

* Teacher candidates generated: **660** of 660 planned
* Passed all checks before repair: 277
* Instructions repaired (bank/FY prefixed from metadata; responses unchanged): **142** — of these, 142 passed ALL checks on re-validation
* Passed after repair, before de-duplication: 419
* Duplicates removed: 1
* **Teacher examples accepted (auto-checked): 418** (minimum 300: met)
* Derived abstention examples: 50 auto-checked of 50
* Excluded by owner decision (configs/exclusions.yaml): 2
* Rupee-glyph normalisation (rupee-glyph-H-v1, 'H' -> '₹'): 6 candidates normalised (6 of them accepted), 1 excluded as ambiguous; banks using 'H' for ₹: axis, hdfc, kotak, sbi
* **Final dataset: 468** — train 379 (axis_fy2023, axis_fy2024, axis_fy2026, hdfc_fy2024, hdfc_fy2025, hdfc_fy2026, icici_fy2023, icici_fy2025, icici_fy2026, kotak_fy2023, kotak_fy2025, kotak_fy2026, sbi_fy2023, sbi_fy2024, sbi_fy2025, sbi_fy2026), validation 43 (hdfc_fy2023, icici_fy2024), test 46 (axis_fy2025, kotak_fy2024)
* Cross-split overlap clean: True; removed cross-split near-duplicates: 0

## Removal waterfall (each rejected item counted once, at the first check it fails, in this order)

| Check | Items removed |
|---|---|
| comparison without two figures (quality) | 75 |
| number not grounded (value + unit) | 45 |
| instruction not a question (quality) | 41 |
| unsupported comparative claim (quality) | 24 |
| response length | 19 |
| summary bullets | 14 |
| target reported as actual (quality) | 9 |
| comparison that compares nothing (quality) | 5 |
| parse / missing fields | 2 |
| excluded by owner decision (configs/exclusions.yaml) | 2 |
| compared figures not from same statement (quality) | 2 |
| ambiguous 'H' rupee glyph (excluded) | 1 |
| duplicate instruction | 1 |
| unsupported direction (quality) | 1 |
| terminology term missing | 1 |

## Items failing each check (non-exclusive)

| Check | Before repair | After repair |
|---|---|---|
| excluded by owner decision (configs/exclusions.yaml) | 2 | 2 |
| ambiguous 'H' rupee glyph (excluded) | 1 | 1 |
| parse / missing fields | 2 | 2 |
| leakage | 0 | 0 |
| source reference | 0 | 0 |
| number not grounded (value + unit) | 45 | 45 |
| metric mismatch (quality) | 0 | 0 |
| unsupported comparative claim (quality) | 25 | 25 |
| unsupported direction (quality) | 1 | 1 |
| target reported as actual (quality) | 11 | 11 |
| direction contradicts figures (quality) | 0 | 0 |
| compared figures not from same statement (quality) | 2 | 2 |
| comparison without two figures (quality) | 82 | 82 |
| comparison that compares nothing (quality) | 65 | 65 |
| quantitative question without figure (quality) | 0 | 0 |
| instruction not a question (quality) | 83 | 83 |
| teacher declined | 3 | 3 |
| chat / JSON artefact | 0 | 0 |
| self-added citation | 0 | 0 |
| response length | 26 | 26 |
| summary bullets | 16 | 16 |
| terminology term missing | 2 | 2 |
| instruction refers to 'the excerpt' | 0 | 0 |
| other format | 0 | 0 |
| instruction missing bank / FY | 144 | 2 |
| duplicate instruction | 0 | 1 |

## Pass rate by category (after repair, before de-duplication)

| Category | Candidates | Passed |
|---|---|---|
| terminology | 110 | 57 |
| comparison | 140 | 31 |
| summary | 110 | 89 |
| fact_extraction | 220 | 179 |
| unit_interpretation | 80 | 62 |

Random accepted examples: `results/dataset/accepted_examples_sample.md` (generated dataset content, git-ignored).
