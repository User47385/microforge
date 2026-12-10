#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TXT="${1:-data/corpus.txt}"
PARAMS="${2:-1M}"
CTX="${3:-512}"
exec ./mforge train-txt --txt "$TXT" --params "$PARAMS" --context "$CTX"
