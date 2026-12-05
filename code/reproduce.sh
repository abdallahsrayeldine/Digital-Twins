#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Abdallah Srayeldine and co-authors
# SPDX-License-Identifier: Apache-2.0
#
# One command for both parts.
#   bash reproduce.sh demo     synthetic data only: tests and demos
#   bash reproduce.sh          main experiments and network tables (downloads data; a few hours)
#   bash reproduce.sh all      as above, with all seven tabular datasets (see column-splitting/SOURCES.md)
set -euo pipefail
cd "$(dirname "$0")"
MODE="${1:-full}"
case "$MODE" in
  demo) COLUMNS_MODE=demo;   NETWORK_MODE=demo ;;
  full) COLUMNS_MODE=public; NETWORK_MODE=full ;;
  all)  COLUMNS_MODE=all;    NETWORK_MODE=full ;;
  *) echo "usage: bash reproduce.sh [demo|full|all]"; exit 2 ;;
esac
echo "#### column splitting"
bash column-splitting/reproduce.sh "$COLUMNS_MODE"
echo "#### vertex splitting"
bash vertex-splitting/reproduce.sh "$NETWORK_MODE"
echo "#### done"
