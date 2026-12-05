# Split to Protect: draft form answers (5 December 2026)

Draft, not ready to submit: co-recipient role wording, lead profile link, video link and a public repository are missing.

## Title

Split to Protect: a person-checkable linking budget for lifelong health twins

## Proposal (793 of 800 words)

**Idea.** A health twin is a lifetime of linked entries about one person. We protect it by splitting one data element into two or more, so each piece says less than the whole, yet the key holder rejoins them.

A column split replaces a sensitive value by several columns of random-looking shares. A row split replaces one patient identifier by several separate identities, each holding part of the history. We model both as vertex splits in a bipartite graph, a general picture of tables or patient–gene relations: identifier copies divide its links; attribute copies keep every link and divide its weight. In our unpublished network work, deciding whether few node splits can anonymise degrees is NP-complete, even splitting one side of a bipartite graph; that concerns degrees, not linking.

**Tested: columns.** In our prototype, a secret seed, a secret value table and a row number turn a sensitive value into three share columns, plus optional decoys. On seven public datasets (101,766 to 1.47 million rows), trained detectors could not tell shares from decoys beyond chance (one marginal exception in 28 comparisons); as a group, both stand out from ordinary columns.

Known failures: a thief can confirm a guessed secret, without the value table or knowing which columns are shares, from a readable column depending on a split attribute (six of seven attributes, three datasets); knowing them, from two dependent split attributes (six of seven datasets). One masked column with the same value table fared the same in our tests, in less space: three columns showed no advantage.

**Open problem.** Medical histories are strongly dependent: readable dates, codes and measurements may tie your identities together without breaking any share. Row splitting is untested.

**Novelty.** Table partitioning, multiple pseudonyms, secret sharing and node splitting exist. Location-privacy schemes already let users change pseudonyms when measured privacy falls too low (Freudiger et al., 2009), and patient-controlled medical pseudonyms have been proposed (Neubauer and Heurix, 2011). Changing pseudonyms often enough provably defeats statistical matching in ever larger populations, and dependence weakens this (Takbiri et al., 2019, 2020). Our searches found no finite-population version for health records: a person-checkable budget, computed from one history, deciding when its identity must split.

**Privacy claim.**

*Protected:* split values, and the link between your identities.

*Against:* a thief with one copy of the store, the method, public statistics and perhaps a few of your records, but not your keys. Watched queries, two copies, compromised devices and stolen keys are outside.

*Meaning for you.* Today: with a strong key, your row-keyed share columns cannot be told from random columns, up to the security of a pseudorandom function (proof sketch). Readable columns may still predict hidden values. Nothing yet bounds identity linking. A standard change-of-measure bound is our start. A thief holds one identity x and nothing else about you, and seeks its single partner Y, placed uniformly at random among n candidates; the others are independent draws from Y's population distribution, independent of x and Y. For any τ fixed beforehand, success is at most Pr[log P(Y|x)/P(Y) > τ] + e^τ/n. Certifying 5% among 10,000 needs τ below 6.2 nats. It is an average, not your personal guarantee. Joint matching can exceed it; handling that, known records, imperfect models and split timing is the research.

*Over a lifetime:* nothing is guaranteed today. Each identity will ledger the linking evidence each record adds; a spent budget starts a new identity. Several identities together may link what no pair does, so each new one has a price. Traits that link on their own, such as a rare chronic diagnosis, must be column split.

*Cost in usefulness:* you rebuild records exactly. Splitting five retail-table attributes took 62 bytes per row, not 28 (136 with decoys); two use other encodings whose columns confirm a guess of their key, which must be strong and separate. The host loses ordinary computation on share columns, and the value table needs refitting: after 5% more invoices, 31% of new rows did not fit. Row splitting hides cross-identity trends from the host, to be measured.

**Deciding experiment.** On synthetic patients with controlled dependence, we set budgets on one half and attack the other, knowing the generator and everything but keys, matching identities jointly. Baselines include the best fixed interval, fixed entry count and split-on-rare-code. With thresholds published first, the idea fails if links exceed the stated risk, budgets barely beat the baselines, or safety needs identities too short to be useful.

**Relevance and openness.** Nearest the call's Aggregation line, we aim at a per-person bound stated before records reach a store, tracked as they accumulate, tested by attacks; removal and twin outputs are outside. Splitting runs on the person's device. Code is open source from the first commit, data synthetic or public, negative results reported.

## Main research question (56 of 150)

When a person's longitudinal health record is split, with sensitive attributes in keyed share columns and the patient identifier divided into several identities, how much dependent history can each identity hold while a thief with one stolen copy of the store, who knows the method but no keys, links identities with at most a stated probability?

## Main claim and test (148 of 150)

Claim: for one synthetic person's record split into several identities, a budget computed on their device under a stated data model keeps linking within a stated risk while allowing longer identities than simpler rules meeting that risk.

Test: generator settings, budget rule, baselines and thresholds are published before test data are drawn. Baselines are the best fixed time interval, fixed entry count and split-on-rare-code. Attackers know everything but keys and link identities jointly, using likelihood ratios, clustering and a trained classifier among 10,000 candidates.

Pass, in the most distinctive tenth before splitting: the upper 95% confidence limit on identities whose top-ranked partner is a sibling is at most 5%; median identity length there is at least 25% above the best baseline meeting that limit, and at least ten visits; if no baseline qualifies, ten visits suffices. We also report the share of persons with any link. Otherwise reject.

## Requested amount and duration

CHF 12500, 12 months.

## Budget justification (95 of 100)

CHF 11,040 personnel, USD 13,470 at 1.22 USD per CHF, at institutional assistant rates (USD 4.5 per student hour, USD 1,050 per graduate month): one junior researcher works 400 hours over five months, then seven months full-time; another works 960 hours over twelve months. They build the synthetic generator, attacks, baselines, row splitting and person-side check, and extend the bound to joint matching. CHF 1,460 cloud compute: repeated synthetic populations of 10,000, joint matching, classifier training and reruns for each code check. Data are synthetic or public. Supervision is unpaid. No overhead or software licence.

## Data and ethics (129 of 150)

The proposed study and the demonstration use only synthetic patients; no new patient data are collected or requested. Our synthetic longitudinal generator will be released openly with its dependence settings (data CC0, code Apache-2.0). Earlier column-splitting results, reported above, used public research tables, one of them a public hospital dataset (UCI Diabetes 130-US, CC BY 4.0); we link to sources and redistribute nothing without that right. We never attempt to identify anyone.

Risks: a privacy claim may be trusted beyond its scope, so every release states attacker, assumptions and failures beside results. Attacks target synthetic people only. Synthetic dependence may be weaker than real medical dependence; we report that limit and claim nothing clinical. Any later work on real records would first need a legal basis and ethics approval.

## AI tools used (121 of 150)

We use AI assistants openly. Claude (Anthropic) helped draft and edit this application, search and check literature, re-run our code, prepare the repository and demonstration, and red-team the claims. The column-splitting paper and code, and the earlier draft of this proposal, were also prepared with AI assistance (ChatGPT drafted the first proposal version). No other AI tools were used in either paper or its code. AI output is treated as unverified until checked against a paper, a result file, a re-run, a proof or the cited source. The research itself will use AI assistants for code and review, never as a substitute for proofs or measured results, and never on real patient data. The lead applicant remains responsible for every claim.

