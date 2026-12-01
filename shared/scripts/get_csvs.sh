#!/usr/bin/env bash
# Download the raw logs of one or more regulations, parse them, and write flat CSVs under data/csv/<reg>/
# (games, pokemon, players + README with every column).  Needs `pip install -e .` and `huggingface_hub`.
#
#   bash shared/scripts/get_csvs.sh 2026regf             # one regulation (~1.5 GB download, 15-30 min)
#   bash shared/scripts/get_csvs.sh 2026regf 2025regg    # several
#   TURNS=1 GZIP=1 bash shared/scripts/get_csvs.sh 2026regf   # also the turn-by-turn table; write .csv.gz
set -euo pipefail
cd "$(dirname "$0")/../.."
[ $# -gt 0 ] || { echo "usage: bash shared/scripts/get_csvs.sh <regulation> [...]   e.g. 2026regf" >&2; exit 2; }
flags=()
[ "${TURNS:-0}" = 1 ] && flags+=(--turns)
[ "${GZIP:-0}" = 1 ] && flags+=(--gzip)
for reg in "$@"; do
  if [ ! -f "data/processed/gen9vgc$reg/battles.parquet" ]; then
    ls data/raw/logs_gen9vgc$reg*.json >/dev/null 2>&1 || python -m vgcparse download --only "gen9vgc$reg.json" "gen9vgc${reg}bo3.json"
    python -m vgcparse extract "data/raw/logs_gen9vgc$reg*.json" --out data/processed --workers 4 --no-events
  fi
  python -m vgcdata csv --regulation "$reg" --out data/csv "${flags[@]}"
done
