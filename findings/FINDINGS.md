# Findings and open issues, 5 December 2026

## Re-runs
- Column splitting: fresh-clone `bash reproduce.sh` finished with exit code 0 after 75 minutes on 2 cores; 25 tests passed; 47 of 51 compared
  result files were identical and 4 differed because the saved bucketed `e16` runs hold 8 repetitions and the re-run 10. Results on the four
  Kaggle datasets rest on saved files.
- Vertex splitting: full regeneration compared 297 values with 0 differences (timings differ). The fresh-clone check covered the synthetic part;
  the network download step of the full command was not tested.
- One masked column (`SKAS_LAYOUT=spread1`): main battery on Online Retail II, TPC-H and Diabetes, 15 of 15 runs finished with exit code 0. Results
  are in `code/column-splitting/results/one_column/`. `reproduce.sh` has not been run end to end since this was added.

## Decision of 5 December: the merged proposal and code use one masked column
The paper stays as it is. On three public datasets one column matched three: detectors above the permutation band in 0 of 12 comparisons (three
columns: 1 of 12); guesses confirmed by a readable column for the same 6 of 7 row-level attributes; two dependent secrets single out the seed on
TPC-H and Diabetes in both; known-row false-accept rates identical; 31% of new rows not fitting after 5% more invoices in both. Storage with standard
integer types is higher for one column on five Retail attributes: 68 against 62 bytes per row, 268 against 136 with covers (59 and 196 if 5-byte
columns are allowed). Neither weakness is repaired by the change.

The four Kaggle datasets are not needed for the proposal, which claims three datasets. They, and the earlier Retail-only experiments, would be
needed before a one-column version of the paper.

## Findings that affect the column-splitting paper (the paper has not been edited)
1. A guessed seed can be confirmed, without the value table, from one split attribute plus a readable column that depends on it (experiment `e18`;
   Online Retail II, TPC-H, Diabetes 130-US). The attacker is given the column assignment. Statements that one split attribute cannot be used to
   confirm a guess do not hold in that setting.
2. Compared afterwards (`e19`): three share columns showed no advantage over one masked column carrying the same value table. The thief also does
   not need to know which columns hold an attribute: 6 of 7 row-level attributes were confirmed on three datasets, identically in both layouts.
   Proposed paper wording: `CORRECTIONS-column-paper.md` (awaiting approval; the paper is unchanged).
3. Bucketed conditioning weakens but does not clearly remove the dependence cue on Diabetes (AUC 0.74 saved, 0.77 re-run).

## Open issues
| Issue | Who |
|---|---|
| Correct the single-attribute claim in the column-splitting paper | Abdallah, Dr. Faisal |
| Approve the proposed paper corrections, and decide whether the paper also moves to one column (then re-run all seven datasets) | Abdallah, Dr. Faisal |
| Decide patent and publication timing before any repository goes public | Dr. Faisal, grants office |
| Grants office form (proposal, budget, external list) by 8 December | Dr. Faisal |
| Confirm pay rates, employer charges, unpaid supervision and scholarship rules for student pay | Dr. Faisal, Abdallah, LAU |
| Double-funding check against existing grants | Dr. Faisal |
| Role wording for Abdallah and Hala; lead profile link | Dr. Faisal, Hala, Abdallah |
| Network-paper co-authors confirm Apache-2.0 | Abdallah |
| Make the earlier public repository `Vertex-Splitting-Paper` private (agreed on 5 December; it has been public since April 2026) | Abdallah |
| Push the `public-code` branch to a new public repository, archive it (Zenodo, Software Heritage), test the link signed out | Abdallah |
| Record the video and add its link | Abdallah, Dr. Faisal |
| Public repository and video name the team: anonymity risk for application review and double-blind venues | Dr. Faisal, Abdallah |
