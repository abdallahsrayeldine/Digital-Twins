<!--
SPDX-FileCopyrightText: 2026 The SKAS authors
SPDX-License-Identifier: Apache-2.0
-->
# SKAS: seed-keyed protection of sensitive columns

Splitting protects data by keeping one data element in more than one piece. This folder holds the **column** case: each sensitive column of a table is
stored as a random-looking **masked column**, derived from a secret seed and a secret value table that the owner keeps, mixed with optional cover columns.
The key holder restores the values exactly.

An earlier layout stored three share columns per attribute. A comparison on 5 December 2026 found that it resisted the attacks no better than one column, so
the project uses one column. Both layouts are in the code: `SKAS_LAYOUT=spread1` (one column) or `spread3` (three, the default of the experiment scripts,
used by the saved files in `results/` and by the paper). One-column results are in `results/one_column/`.

This is research code, not a production tool, and **it is not safe for real patient data**.

## Demo: one synthetic patient

```bash
bash reproduce.sh demo
```

It creates a virtual environment, installs the pinned versions, runs the tests and then the demo on 2,000 invented visits of one invented patient
(`demo/synthetic_patient.py`; a copy of the table is in `demo/sample/`). The demo shows, in order: what the host stores; exact rejoining with the secret;
plausible but false values under a wrong secret; guess testing on one attribute alone; **two known failures**, where the true secret is singled out by one
protected attribute together with a readable column that depends on it, and by two dependent protected attributes (in both, the attacker is given which
stored column holds each attribute); the insert limit; and storage cost. `python demo/run_demo.py --secure` uses a fresh random secret (the default is a
fixed, reproducible test mode), and `--layout spread3` shows the three-column layout.

## What is claimed, and what is not

**Threat model.** The attacker holds one full copy of the stored table, knows the method, has public auxiliary data, may know some rows, and can guess seeds
offline. Watched queries, two snapshots, a compromised client device, side channels and stolen keys are outside the model.

| Statement | Status |
|---|---|
| Under a strong (high-entropy) key, masked columns cannot be told from random columns | up to the security of the pseudorandom function; proof sketch (written for three shares) |
| Trained detectors did not tell masked columns from cover columns apart beyond chance | one column, three public datasets: 0 of 12 comparisons above the 95% permutation band (`results/one_column/g_*_stealth.csv`). Three columns, seven datasets: one marginal exception in 28. In both, masked and cover columns stand out from ordinary columns |
| A guessed seed can be confirmed, without the value table, from one protected attribute and a readable column that depends on it | **known failure** in both layouts: 6 of 7 row-level attributes on the three datasets, even without knowing which stored column holds the attribute (`e18`, `e19`) |
| In a synthetic control with no readable dependence, our test did not confirm a guessed seed | tested in the demo; relies on the secret value table, and a failed test is not a proof |
| A guessed seed can be confirmed from two dependent protected attributes, without the table | **known failure**: one column, two of three datasets (`results/one_column/e16_*`); three columns, six of seven (`results/e16_*`) |
| A single keyed mask per column plus covers, without a value table, was as hard for the column finder under a strong key, and cheaper | measured on Online Retail II (`experiments/e12_baseline.py`) |
| Three share columns protect more than one masked column carrying the same value table | **no advantage found** against these attacks (`e19` and `results/one_column/`, three datasets) |
| One column is cheaper than three | **not in general**: five Online Retail II attributes take 68 bytes per row against 62 with standard integer types, and 268 against 136 with covers, which must be as wide as the stored column (59 and 196 if 5-byte columns are allowed) |
| New rows can be added without refitting the value table | **no**: after 5% more invoices, 31% of new rows did not fit (both layouts) |
| Readable columns reveal nothing about hidden values | **not claimed**; they may predict them |
| Splitting rows or patient identifiers | **not implemented here** and untested |

## Rebuilding the results

| Command | Data | What it rebuilds |
|---|---|---|
| `bash reproduce.sh demo` | synthetic only | tests and demo |
| `bash reproduce.sh` | Online Retail II (downloaded and checksummed), TPC-H (generated), Diabetes 130-US (fetched) | main experiments on three of the seven datasets, with three columns and then with one (about three hours on 2 cores), then comparisons with the saved results in `build/` |
| `bash reproduce.sh all` | the above plus four Kaggle datasets that you place in `data/raw/` (see `SOURCES.md`) | all seven datasets and the summary table rows |

Requirements: Linux (tested; macOS has not been tried), `bash`, Python 3.13, network access for packages and datasets. No paid software. `requirements.txt` pins every version.
The saved files in `results/` are never overwritten; re-runs happen in `build/run/`. What was re-run for this release, and what rests on saved files, is
recorded in `docs/RERUN.md`.

`run_all.sh` is the older in-place script that records the order of the full runs; prefer `reproduce.sh`.

Masks come from the pseudorandom function; other randomness comes from the operating system unless an integer `rng_seed` selects the reproducible test mode
that the experiment scripts use.

## Method in brief

Three families of splitting functions, keyed by a secret seed and a stored row id:
- **Spread:** a value is encoded through a secret value table with a random value order into a 33-bit number, which is stored with a per-row PRF mask, either
  whole (`spread1`, one column) or as three 11-bit chunks (`spread3`). A wrong seed decodes to plausible false values.
- **Equality:** a keyed tag with bucketed frequency smoothing, so equal values can be matched. The tag column is identifiable; this leakage is stated.
- **Sum:** telescoping masks, so range sums are exact (no plausible-false-value behaviour; needs an independent high-entropy key).

**Cover columns** and **context-keyed masks** (for attributes that are constant within a context, such as the customer of an invoice) support stealth.

## Layout

| Path | Content |
|------|---------|
| `skas/` | the package: `prf.py` (AES-based PRF), `encoders.py` (value table, rank and conditional encoders), `families.py`, `relation.py` (`split_relation`, `reconstruct_relation`, `Admin`), `attack.py` (attacker without the table) |
| `demo/` | synthetic single-patient longitudinal demo and a sample of its data |
| `tests/` | unit tests; on a clean clone they use an invented retail-like table, and use Online Retail II once it has been prepared |
| `experiments/` | one script per experiment; `data_prep.py` and `g_prep.py` prepare data, `g_run.py` is the generic battery, `build_tables.py` builds summary rows |
| `results/` | saved result CSVs (three columns); `results/one_column/` the one-column battery; `results/sorted_backup/` earlier runs with a sorted value order |
| `tools/` | dataset download and result comparison |
| `docs/` | re-run record and archiving steps |

## Experiments and result files

| Script | Question | Output in `results/` |
|---|---|---|
| `g_run.py <dataset> <reps>` | stealth detectors, uniformity tests without the table, known-row false-accept rate, storage and time cost | `g_<dataset>_*.csv` |
| `e16_joint.py <dataset> <reps> <wrong seeds> [bin]` | seed verification without the table from the joint structure of two secrets | `e16_*.csv` |
| `e18_readable_column.py <dataset> <reps> <wrong seeds>` | seed verification without the table from one split attribute and one readable column | `e18_*.csv` |
| `e17_ks_check.py` | fresh-seed repeat of the Diabetes uniformity test | `e17_*.csv` |
| `e19_layouts.py <dataset> attack\|hide` | three share columns against one masked column with the same value table: guess testing with the column assignment unknown, column finder, detectors, cost | `e19_*.csv` |
| `layout.py` | the switch between the two layouts (`SKAS_LAYOUT`); read by `g_run`, `e8`, `e14`, `e16`, `e17`, `e18` | |
| `e19_recheck.py` | the two one-column detector results below p = 0.05, repeated with 499 label permutations | `e19_recheck.csv` |
| `e12_baseline.py` | PRF-mask baseline: column finder, distance from auxiliary marginals, known rows, cost | `e12_*.csv` |
| `e15_tag_finder.py` | column finder against the equality tag column | `e15_*.csv` |
| `e14.py retail known\|inserts` | known rows with an attacker-fitted table; inserts and drift | `e14_*.csv` |
| `e1*`, `e5*`, `e6*`, `e7*`, `e8`, `e9*`, `e10`, `e11*`, `d5`/`d6` | earlier Online Retail II experiments | files with the same prefix |
| `p2_corpus*.py` | schema scan of 35 UCI tables (1,137 columns) for share-like columns | `p2_corpus_*.csv` |

## Notes on the saved results

- The single-attribute uniformity tests (`g_*_t2_*`) look at one attribute's values on their own. They do not test it against readable columns; `e18` does, and finds the failure above. `e18` gives the attacker the column assignment; `e19` does not and reaches the same verdicts.
- Results of the Online Retail II experiments dated 20 November 2026 come from an earlier version of this code; those dated 26 November 2026 were produced with this code.
- The conditioning rule's candidate limit (100 distinct values) was reconstructed; with 1,000 the rule would condition Diabetes `diag_1` on `diag_2`.
- The Chinook/Northwind schema scan has no script in this repository.
- The ablation runs with binned conditioning completed 8 repetitions (TPC-H, Diabetes, Olist) and 4 (Home Credit), fewer than the 10 and 5 in `run_all.sh`.
- The equality and sum families have not been re-run on the newer datasets, and no production-schema scan has been run.

## Related code

Splitting also applies to networks, where it splits vertices: [`../vertex-splitting/`](../vertex-splitting/README.md).

## Licence

Code: Apache License 2.0 ([`../LICENSE`](../LICENSE)). Saved result files and synthetic sample data: CC0 1.0, except rows quoted from Online Retail II (CC BY 4.0); see `REUSE.toml`.
Datasets are not redistributed; their sources and licences are in `SOURCES.md`.
