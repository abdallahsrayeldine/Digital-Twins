<!--
SPDX-FileCopyrightText: 2026 The SKAS authors
SPDX-License-Identifier: Apache-2.0
-->
# What was re-run for this release

Date: 5 December 2026. Machine: cloud container, 2 CPU cores, Linux. Python 3.13 with the versions pinned in `requirements.txt`.

## Re-run on the three datasets that download without an account

Online Retail II, TPC-H (generated) and Diabetes 130-US: `g_run.py`, `e16_joint.py` (plain and bucketed), `e12_baseline.py`,
`e15_tag_finder.py` (Online Retail II, TPC-H), `e14.py` (known rows, inserts), `e17_ks_check.py` and `e18_readable_column.py`.

Of 51 result files compared with the saved ones, 47 were identical (timing columns ignored) and 4 differed:

| Files | Difference |
|---|---|
| `e16_tpch_bin_raw.csv`, `e16_diabetes_bin_raw.csv` | The saved files hold 8 repetitions, the re-run 10. The 8 shared repetitions are identical. |
| `e16_tpch_bin_summary.csv`, `e16_diabetes_bin_summary.csv` | Follows from the above. Median chi-square, true against wrong seeds: TPC-H 848 / 225 saved, 866 / 225 re-run; Diabetes 258 / 223 saved, 254 / 224 re-run. |

The `e18` files were produced for this release, so their match shows repeatability, not agreement with an earlier run.

## Added later on 5 December: `e19_layouts.py`

Three share columns against one masked column carrying the same value table, conditions, key and non-PRF randomness, on the three datasets above.

| Question | Three share columns | One masked column |
|---|---|---|
| Seed-space values under the true seed | identical in every repetition (checked for every secret attribute) | identical |
| Guessed seed confirmed in 3 of 3 repetitions against 20 wrong seeds, column assignment unknown, right column singled out | 6 of 7 row-level attributes (not TPC-H `l_quantity`) | the same 6 of 7 |
| Column finder, hits on row-level attributes, 70 trials (expected if picking at random among row-level columns) | 2 (8.3) | 0 (3.4) |
| Column finder, hits on context-level attributes, 30 trials (expected likewise) | 6 (15.0) | 8 (7.5) |
| Detectors, row shares against row covers (6 tests, 60 label permutations) | none below p = 0.05 | two below 0.05 (retail logistic regression 0.049, Diabetes gradient boosting 0.033); with 499 permutations (`e19_recheck.py`) 0.072 and 0.052 |
| Detectors, shares and covers against ordinary columns | separable (AUC 0.91 to 1.00) | separable (AUC 0.98 to 1.00) |
| Storage per attribute in whole-byte columns | 6 bytes | 5 bytes |

Limits: three datasets; context-level attributes were not guess-tested; the finder has only 10 trials per attribute; the one-column detector tests have two or
three positive columns per repetition and little power. These runs were made directly with the script, not through `reproduce.sh`, which has not been run
end to end since the `e19` lines were added. A first run of the finder broke ties between identical signatures in favour of the stored columns; the
script now visits candidates in random order and the saved finder files come from that version.

## Added later on 5 December: the main battery with one column

`SKAS_LAYOUT=spread1` for `g_run` (20 repetitions), `e16` (5 to 10), `e18` (3), `e14` known rows and inserts (20), `e17` (20) and `e8`, on Online Retail II,
TPC-H and Diabetes 130-US: 15 runs, all finished with exit code 0 (30 minutes, two at a time). Saved in `results/one_column/`. The scripts with the default
`spread3` reproduced the saved `e16` Retail summary (spot check; the other three-column files were not re-run after the switch was added).

| Question | Three columns (saved) | One column |
|---|---|---|
| Detector comparisons above the 95% permutation band (12 per layout) | 1 (TPC-H, gradient boosting, row level) | 0 |
| Two dependent secrets single out the true seed (`e16`) | TPC-H and Diabetes, not Retail | the same |
| Same with bucketed conditioning, chi-square AUC | TPC-H 1.0; Diabetes 0.74 (8 repetitions) | TPC-H 1.0; Diabetes 0.76 (10 repetitions) |
| One secret and a readable column single out the true seed (`e18`) | 6 of 7 row-level attributes | the same 6 of 7 |
| Known rows, median log10 false-accept probability (Retail, TPC-H, Diabetes) | -3.8, -8.6, -5.6 | the same |
| Fresh-seed uniformity test on Diabetes (`e17`), smallest p over four attributes | 0.003 (`num_medications`) | 0.066 |
| New rows not fitting the table after 5% more invoices | 31% | 31% |
| Five Retail attributes, bytes per row, standard integer types (with covers) | 62 (136) | 68 (268) |

Limits: three datasets; the four Kaggle datasets and the earlier Retail-only experiments (`e1` to `e11`, except the cost run `e8`) have not been run with one
column. `reproduce.sh` has not been run end to end since this section was added.

## Rests on saved result files only

- Everything on Olist, Instacart, Rossmann and Home Credit: they need a Kaggle account.
- All other experiment scripts and result files not listed above, including the results the paper dates 20 November,
  which came from an earlier version of the code.

## Where the results disagree with earlier statements

1. **A guessed seed can be confirmed from one split attribute.** The earlier single-attribute tests looked at the attribute's values alone.
   `e18` adds a readable column that depends on the attribute and singles out the true seed without the value table, on all three datasets.
   Statements that one split attribute cannot be used to confirm a guess do not hold in that setting. The attacker is given the column assignment.
2. **Bucketed conditioning weakens the dependence cue on Diabetes but does not clearly remove it.** The AUC of the statistic is 0.74 in the
   saved summary and 0.77 in the re-run, against 0.5 for chance.
3. **The masked-column baseline (`e12`) has no value table.** It does not show what three share columns add over one masked column carrying the same
   table encoding. That comparison was run afterwards (`e19`, below) and found no advantage for three columns.
4. Earlier notes name pandas 3.0; this release pins pandas 3.1.2.

## The one-command rebuild


Checked on a fresh clone of the repository on 5 December 2026 with `bash reproduce.sh` (default mode). It finished with
exit code 0 after 75 minutes on 2 CPU cores: the 25 tests passed, the synthetic single-patient demo ran (including the
two cases marked as known failures), the three datasets were fetched, the experiments listed above ran, and
`build/comparison.md` reported the same 47 identical and 4 differing files as in the table above.

The `all` mode, which also needs the Kaggle datasets, was not run.
