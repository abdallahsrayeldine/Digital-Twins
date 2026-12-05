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
   table encoding. That comparison has not been run.
4. Earlier notes name pandas 3.0; this release pins pandas 3.1.2.

## The one-command rebuild


Checked on a fresh clone of the repository on 5 December 2026 with `bash reproduce.sh` (default mode). It finished with
exit code 0 after 75 minutes on 2 CPU cores: the 25 tests passed, the synthetic single-patient demo ran (including the
two cases marked as known failures), the three datasets were fetched, the experiments listed above ran, and
`build/comparison.md` reported the same 47 identical and 4 differing files as in the table above.

The `all` mode, which also needs the Kaggle datasets, was not run.
