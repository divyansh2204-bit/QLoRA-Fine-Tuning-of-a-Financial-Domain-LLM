# Dataset build report (scripts/build_dataset.py)

* Teacher candidates generated: **660** of 660 planned
* Passed all checks before repair: 104
* Instructions repaired (bank/FY prefixed from metadata; responses unchanged): **145** — of these, 145 passed ALL checks on re-validation
* Passed after repair, before de-duplication: 249
* Duplicates removed: 1
* **Teacher examples accepted (auto-checked): 248** (minimum 300: NOT met)
* Derived abstention examples: 30 auto-checked of 30
* Splits NOT written (too few examples); preview: {'train': 195, 'validation': 27, 'test': 26}

## Removal waterfall (each rejected item counted once, at the first check it fails, in this order)

| Check | Items removed |
|---|---|
| instruction refers to 'the excerpt' | 73 |
| response length | 73 |
| number not grounded (value + unit) | 69 |
| parse / missing fields | 44 |
| unsupported comparative claim (quality) | 39 |
| comparison without two figures (quality) | 33 |
| quantitative question without figure (quality) | 30 |
| target reported as actual (quality) | 11 |
| comparison that compares nothing (quality) | 10 |
| summary bullets | 9 |
| instruction not a question (quality) | 7 |
| direction contradicts figures (quality) | 6 |
| compared figures not from same statement (quality) | 4 |
| terminology term missing | 1 |
| unsupported direction (quality) | 1 |
| duplicate instruction | 1 |
| metric mismatch (quality) | 1 |

## Items failing each check (non-exclusive)

| Check | Before repair | After repair |
|---|---|---|
| parse / missing fields | 44 | 44 |
| leakage | 0 | 0 |
| source reference | 0 | 0 |
| number not grounded (value + unit) | 69 | 69 |
| metric mismatch (quality) | 1 | 1 |
| unsupported comparative claim (quality) | 47 | 47 |
| unsupported direction (quality) | 2 | 2 |
| target reported as actual (quality) | 13 | 13 |
| direction contradicts figures (quality) | 12 | 12 |
| compared figures not from same statement (quality) | 17 | 17 |
| comparison without two figures (quality) | 51 | 51 |
| comparison that compares nothing (quality) | 31 | 31 |
| quantitative question without figure (quality) | 31 | 31 |
| instruction not a question (quality) | 9 | 9 |
| teacher declined | 21 | 21 |
| chat / JSON artefact | 0 | 0 |
| self-added citation | 0 | 0 |
| response length | 79 | 79 |
| summary bullets | 12 | 12 |
| terminology term missing | 1 | 1 |
| instruction refers to 'the excerpt' | 96 | 96 |
| other format | 0 | 0 |
| instruction missing bank / FY | 370 | 225 |
| duplicate instruction | 0 | 1 |

## Pass rate by category (after repair, before de-duplication)

| Category | Candidates | Passed |
|---|---|---|
| terminology | 110 | 45 |
| comparison | 140 | 27 |
| summary | 110 | 8 |
| fact_extraction | 220 | 132 |
| unit_interpretation | 80 | 36 |

Random accepted examples: `results/dataset/accepted_examples_sample.md` (generated dataset content, git-ignored).
