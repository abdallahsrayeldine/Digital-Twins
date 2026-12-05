# Column-splitting paper: proposed corrections (for approval)

5 December 2026. **The paper has not been edited, and the decision of 5 December is to leave it as it is.** The merged grant proposal and the code moved to one
masked column. This list stays as a record for when the paper is next revised. Line numbers refer to `papers/column-splitting/skas_main.tex`.

## What the evidence now shows

1. A thief without the value table confirms a guessed seed from one split attribute and a readable column that depends on it, for 6 of the 7
   row-level attributes on Online Retail II, TPC-H and Diabetes 130-US (not TPC-H `l_quantity`), in 3 of 3 repetitions against 20 wrong seeds (`e18`).
2. The thief does not need to know which stored columns belong to the attribute: trying every stored column singles out the right one (`e19`).
3. Under the true seed, one masked column carrying the same value table gives exactly the same seed-space values as the three columns, and guesses
   are confirmed for the same attributes (`e19`). Neither the column finder nor the detectors showed a clear difference (two one-column detector results below
   p = 0.05 with 60 permutations gave p = 0.072 and 0.052 with 499). Bit-packed, both take 33 bits per attribute. In whole-byte columns three take
   6 bytes and one 5, but with standard integer types one column takes 8.

Limits: three datasets; context-level attributes were not guess-tested; the attacker knows the method and the attribute names; the detector and finder
comparisons have little power for the one-column layout.

## Decision for the authors first

The three-column split is the paper's central construction, and no tested property favours it over one column with the same table.

- **A (recommended):** keep the title and construction, state plainly that no advantage over one masked column with the same table was found, and
  present the contribution as the value table, covers, the attack analysis and the measured failures.
- **B:** change the construction to one masked column per attribute and re-run the battery. Larger rewrite.

The wording below follows A.

## Corrections

| # | Where | Before | After (proposed) |
|---|---|---|---|
| 1 | Abstract, l. 40 | "For a single attribute, a guessed seed cannot be confirmed from the stored relation by an attacker without the secret value table, which then acts as a second key." | "The values of a single attribute, taken alone, do not confirm a guessed seed to an attacker without the secret value table. A readable column that depends on the attribute does: on three public datasets this confirmed the seed for six of seven row-level attributes, without knowing which stored columns held them." |
| 2 | Abstract, l. 41 | "This protection is partial: when two secret attributes depend on each other, ..." | "Dependence between two secret attributes does the same: ..." (rest of the sentence unchanged) |
| 3 | Abstract, l. 44 | "stealth is no better than a PRF-masked column with matching covers, storage per attribute is three times higher" | "stealth is no better than a PRF-masked column with matching covers, one masked column carrying the same value table leaks the same to a seed guesser, storage per attribute is three times higher than for the baseline" |
| 4 | Introduction, l. 134 | "... from the true ones, as far as single attributes are concerned (we show where this fails)." | "... from the true ones, as far as the values of a single attribute taken alone are concerned; readable and secret columns that depend on it break this." |
| 5 | Contributions, l. 204 and 212 | "We make the shares stealthy and, for a single attribute, the seed hard to verify." / "we also report where this fails, namely for pairs of dependent secrets." | "We make the shares stealthy and make the values of a single attribute, taken alone, uninformative about the seed." / "we also report where this fails: readable columns or secrets that depend on the attribute confirm a guessed seed." |
| 6 | Definitions, l. 571 and 578 | "a guessed seed cannot be confirmed from the stored relation alone ... (for a single attribute, or for attributes that are independent of each other ...)" | "a guessed seed cannot be confirmed from the stored relation alone only if no stored column, readable or secret, depends on the attribute; Section~\ref{sec:eval} shows that this condition usually fails on the data tried." |
| 7 | Proposition on honey behaviour and "Limits", l. 634 | Limits mention joint structure between secrets only. | Add: "Uniformity of one attribute's seed-space values says nothing about their joint distribution with readable columns. Under the true seed that joint distribution keeps the dependence of the data." |
| 8 | Evaluation, new paragraph after l. 724 | none | Report `e18` and `e19`: method (16 bins of the seed-space value against each readable column; every stored column tried as the top piece), 6 of 7 attributes confirmed, TPC-H `l_quantity` not, identical for one column with the same table. Add both scripts to the experiment index (l. 903). |
| 9 | Threats to validity, l. 748 | "an adaptive attacker ... or one that uses the column assignment may do better" | "an adaptive attacker may do better. The column assignment is not needed to confirm a guessed seed from a readable column." |
| 10 | Baseline, l. 758 | "The advantage is that, for a single attribute, a guessed key cannot be confirmed." | "Against this baseline, which has no value table, the difference is that decoded marginals alone do not confirm a guess. That comes from the table, not from using three columns: one masked column with the same table behaves identically, and a dependent readable column confirms the guess in both." |
| 11 | Baseline, l. 760 | "6 bytes per row for the baseline against 18 for SKAS without covers" | Add: "and 24 for one masked column per attribute carrying the same table in a standard 8-byte integer (15 if 5-byte columns are allowed)." |
| 12 | Reading of the comparison, l. 761 | "SKAS is worth its cost when the seed may be weak or guessable, because there the table-free attacker has nothing to test a guess against for a single attribute or for independent attributes, and ..." | "The value table, with one column or three, helps against a weak seed only where no stored column depends on the secret; on the data tried, a dependent column confirmed the seed for six of seven row-level attributes. If the table leaks, one known row narrows the key far less than for the baseline without a table (false-accept probability $10^{-3.8}$ against $10^{-9.2}$)." |
| 13 | Scorecard text, l. 803 | "SKAS buys table-free unverifiability for single attributes and fewer bits per known row at three times the storage of the baseline, and loses the first benefit when secrets depend on each other." | "The value table buys fewer bits per known row at higher storage. Table-free unverifiability holds only without dependent columns, readable or secret." |
| 14 | Scorecard table, l. 818 | Row "Table-free, single attribute: advantage" with "≤0.40, none significant" for SKAS. | Rename to "Table-free, one attribute's values alone". Add a row "Table-free, one attribute with readable columns": SKAS "seed confirmed for 6 of 7 attributes (three datasets)". |
| 15 | Conclusion, l. 830 | "A guessed seed cannot be confirmed from the stored columns of a single attribute by an attacker who lacks the secret value table, which then acts as a second key; this protection does not extend to two secret attributes that depend on each other, ..." | "The stored columns of a single attribute, taken alone, do not confirm a guessed seed without the secret value table. Readable columns or other secrets that depend on it do, ..." (rest unchanged) |
| 16 | Conclusion, l. 831 and 832 | "... no stealthier than a PRF-masked column with matching covers and costs three times the storage per row" / "SKAS is better only on the verification of a single attribute and, on Online Retail II, on bits removed per known row." | "... no stealthier than a PRF-masked column with matching covers, and no better than one masked column with the same value table in the tests made" / "what SKAS gains over the baseline comes from its value table: fewer bits removed per known row on Online Retail II, and no confirmation from decoded marginals alone." |

Also check any other sentence that calls the seed unverifiable or the table a second key. Line 761's last sentence ("the claim is a second key, not a way to make a
weak seed safe on its own") should stay.
