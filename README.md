# Digital Twins: Split to Protect

**Keep this repository private.** It holds unpublished papers, a draft grant application, a budget with pay rates and findings that are not yet in
the papers, in its files and in its history. To publish code, follow `code/docs/PUBLISHING.md`; do not change the visibility of this repository.

One project, one idea: protect data by splitting one data element into two or more. Columns are split in tables (tested, with known failures),
vertices are split in networks (tested for degree anonymity), and splitting a patient identifier into several identities is the proposed, untested
step that the grant application asks to fund.

| Path | Content |
|---|---|
| `proposal/` | draft proposal and form answers (PDF export and plain text) |
| `application/` | eligibility, budget and compliance report; video script, day plan, grants office steps and draft reply |
| `findings/` | findings summary, open issues, proposed paper corrections and re-run records |
| `code/` | both parts of the code with one rebuild command, saved and regenerated results; the branch `public-code` holds this folder alone, ready to publish |
| `papers/column-splitting/`, `papers/vertex-splitting/` | paper sources, unchanged; read the findings before sharing the first |
| `run-logs/` | logs and result comparisons of the re-runs |
| `data/` | the network data files and the tuning log from the working folder of the network paper |

## Quick check

```bash
cd code && bash reproduce.sh demo
```

## Not included

- Raw tabular datasets: `code/column-splitting/SOURCES.md` lists them and the rebuild script downloads those that need no account. Four need a
  Kaggle account. One public dataset (Diabetes 130-US) holds de-identified hospital encounters and is deliberately not copied here.
- The comparison baseline `Liu_Terzi.py`: its public source has no licence.
- Grant office mail and assistant context notes.

Network data files in `data/` come from third-party collections under their own terms; check those before sharing them.

## Live documents

- Proposal and form answers: https://claude.ai/artifact/6VkVrAX435HFAzgh6can51
- Eligibility, budget and compliance: https://claude.ai/artifact/XXPtnYQ25irCWVH9c7pw6c
- Budget sheet: https://claude.ai/artifact/8ST2dnLkZ466cM18eUbDDV
- Video, plan and messages: https://claude.ai/artifact/3o82oujdrotmT4BYALmfQU

The live documents are newer than the exports here once anyone edits them.
