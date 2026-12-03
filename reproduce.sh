#!/usr/bin/env bash
# ==============================================================================
# Ontology-RAG One-Command Reproducibility Suite (0 External Python Dependencies)
# ==============================================================================
# Runs all 3 deterministic verification & reproduction stages in < 10 seconds:
#   Stage 1: 7-Gate SHA-256, Spine Schema, Macro, & Page-Limit Verifier
#   Stage 2: Deterministic Zero-LLM Ontology Graph Builder (from raw benchmarks)
#   Stage 3: From-Scratch Metric & Trajectory Re-Scorer (3,000 Light + 2,850
#            held-out + 9,000 Reader QA + 1,000 Heavy + 2,255 MultiHop-RAG +
#            Cold-Start GCP ~this Audits + 12-Class Subject Extractor Smoke Test)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ROOT_DIR}"

echo "[Stage 1/3] Running Cryptographic SHA-256, Spine Schema & Paper Macro Verifier ..."
python3 -B artifact/scripts/verify_paper_tables.py

echo ""
echo "[Stage 2/3] Reproducing Zero-LLM Ontology Graphs Bit-for-Bit from Raw Benchmarks ..."
python3 -B artifact/scripts/reproduce_zero_llm_graphs.py

echo ""
echo "[Stage 3/3] Re-Scoring All Paper Metrics & Reader QA from Raw Trajectories ..."
python3 -B artifact/scripts/reproduce_from_raw_trajectories.py

echo ""
echo "================================================================================"
echo "SUCCESS: ALL ONTOLOGY-RAG v1.1.0 REPRODUCTION & VERIFICATION SUITES PASSED."
echo "================================================================================"
