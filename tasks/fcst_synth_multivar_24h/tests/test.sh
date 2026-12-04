#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
exec python3 -I -m gymts.verifiers.ts_code \
    --solution-dir /workspace/solution \
    --eval-toml /tests/gymts_eval.toml \
    --private-data /tests/private_data \
    --metadata /tests/metadata.json \
    --out-dir /logs/verifier \
    --worker-user evalworker
