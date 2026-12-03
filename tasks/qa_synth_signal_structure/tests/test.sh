#!/bin/bash
set -euo pipefail
mkdir -p /logs/verifier
exec python3 -I -m gymts.verifiers.ts_qa \
    --answer /workspace/answer.json \
    --spec /tests/qa_spec.json \
    --out-dir /logs/verifier
