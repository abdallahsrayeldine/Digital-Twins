<!--
SPDX-FileCopyrightText: 2026 The SKAS authors
SPDX-License-Identifier: Apache-2.0
-->
# Data sources and licences

No source dataset is redistributed here. Check the terms on each source page before use.

| Dataset | Source | Licence or terms | How it is obtained | Used as |
|---|---|---|---|---|
| Online Retail II (Chen, 2012, doi:10.24432/C5CG6D) | <https://archive.ics.uci.edu/dataset/502/online+retail+ii> | CC BY 4.0 | `tools/fetch_retail.py` (checksummed) | 805,549 rows after cleaning |
| TPC-H | <https://www.tpc.org/tpch/> | TPC terms | generated locally with DuckDB `dbgen`, scale factor 0.1 | 600,572 line items |
| Diabetes 130-US Hospitals (1999–2008) | <https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008> | CC BY 4.0 | `ucimlrepo`, dataset 296 | 101,766 rows |
| Olist Brazilian e-commerce | <https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce> | listed as CC BY-NC-SA 4.0; confirm on the page | Kaggle account | 112,650 order items |
| Instacart Market Basket Analysis | <https://www.kaggle.com/c/instacart-market-basket-analysis> | competition rules | Kaggle account, accept rules | 619,808 lines of 4,000 users |
| Rossmann Store Sales | <https://www.kaggle.com/c/rossmann-store-sales> | competition rules | Kaggle account, accept rules | 1,017,209 store-days |
| Home Credit Default Risk | <https://www.kaggle.com/c/home-credit-default-risk> | competition rules | Kaggle account, accept rules | 1,465,325 bureau records |
| UCI table collection (schema scan) | <https://archive.ics.uci.edu> | per dataset | `experiments/p2_corpus*.py` | 35 tables, 1,137 columns |
| Synthetic patient | `demo/synthetic_patient.py` | CC0 1.0 | generated | demo only; invented, not clinically calibrated |

The Diabetes table is a public research dataset of hospital encounters, not synthetic data. It is not used by the demo; skip it by removing it from `reproduce.sh` if your rules require synthetic data only.

`results/e7d_diagnose_far.csv` quotes a few rows of Online Retail II (CC BY 4.0).

## Layout of `data/raw/` for the Kaggle datasets

`ross/train.csv`, `ross/store.csv` (Rossmann); `hc/home-credit-default-risk/application_train.csv`, `bureau.csv` (Home Credit);
the unzipped Olist files in `olist/`; the unzipped Instacart files in `instacart/`.

## Software

Python 3.13; exact package versions in `requirements.txt`. All are free software; AES comes from the `cryptography` package.
