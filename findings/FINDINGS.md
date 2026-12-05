# Findings and open issues, 5 December 2026

## Re-runs
- Column splitting: fresh-clone `bash reproduce.sh` finished with exit code 0 after 75 minutes on 2 cores; 25 tests passed; 47 of 51 compared
  result files were identical and 4 differed because the saved bucketed `e16` runs hold 8 repetitions and the re-run 10. Results on the four
  Kaggle datasets rest on saved files.
- Vertex splitting: full regeneration compared 297 values with 0 differences (timings differ). The fresh-clone check covered the synthetic part;
  the network download step of the full command was not tested.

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
| Approve the proposed paper corrections, and decide whether to keep three columns | Abdallah, Dr. Faisal |
| Decide patent and publication timing before any repository goes public | Dr. Faisal, grants office |
| Grants office form (proposal, budget, external list) by 8 December | Dr. Faisal |
| Confirm pay rates, employer charges, unpaid supervision and scholarship rules for student pay | Dr. Faisal, Abdallah, LAU |
| Double-funding check against existing grants | Dr. Faisal |
| Role wording for Abdallah and Hala; lead profile link | Dr. Faisal, Hala, Abdallah |
| Network-paper co-authors confirm Apache-2.0 | Abdallah |
| Make the earlier public repository `Vertex-Splitting-Paper` private (agreed on 5 December; it has been public since April 2026) | Abdallah |
| Publish the combined `code/` folder as one public repository, archive it (Zenodo, Software Heritage), test the link signed out | Abdallah |
| Record the video and add its link | Abdallah, Dr. Faisal |
| Public repository and video name the team: anonymity risk for application review and double-blind venues | Dr. Faisal, Abdallah |
