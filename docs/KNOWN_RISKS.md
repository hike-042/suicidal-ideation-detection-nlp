# Known Risks (tracked, not resolved)

Each entry stays here until it is removed by code, not by suppressing a warning.

## R1. Code-executing deserialization of model artifacts
**Status:** open, temporarily accepted. **Removal:** required in P3.

**What:** six Semgrep `avoid-pickle` findings.
- `pickle.dump` in `scripts/train_ml.py` (×2) and `src/features/text_features.py` (×2): writing artifacts.
- `pickle.loads(read_verified(...))` in `src/features/text_features.py` (×2), plus the same pattern in `app/agents/ml_classifier.py`, `src/models/classical_ml.py`, and `joblib.load` in `scripts/demo.py` and `scripts/evaluate.py`.

**Current mitigations:**
1. Nothing is deserialized unless its SHA-256 matches a **human-approved** entry in `app/model_manifest.json` (strict format: algorithm `sha256`, 64 lowercase hex).
2. Training only records **untrusted candidates** (`data/state/artifact_candidates.json`). Promotion needs `python -m scripts.approve_artifacts --reviewer <id>`; a test asserts that script is the only caller. Retraining, feedback, uploads and downloads cannot make an artifact trusted.
3. The exact verified bytes are deserialized (no check/use gap).
4. `torch.load(..., weights_only=True)`.
5. The server's request path does not load any pickle today (the rules engine needs none).

**Residual risk:** a hash match proves "a human approved these bytes", **not** "these bytes are safe". A malicious artifact whose hash was approved would still execute code on load. The manifest also only helps while the code tree and its review process are trusted: anyone who can change both an artifact and `app/model_manifest.json` defeats the check.

**Removal plan (P3):**
- Inference models: ONNX (graph + weights, no Python objects).
- scikit-learn: `skops` with an explicit trusted-types list, or export coefficients and vocabulary to JSON with a validated schema.
- Vocabularies/configs: plain JSON with schema validation.
- None of these is safe "however it is parsed": keep schema validation, provenance and approval for every format.
- Then delete the pickle/joblib load paths and confirm the six findings are gone.

## R2. Single-node state
Rate-limit counters and the feedback-file lock are per process. Mitigation: one worker enforced (`app/main.py`). Removal: shared rate-limit store + database for feedback before scaling out.

## R3. Rules engine generalization
0 of 31 risky dev_v2 rows caught (Claude-authored, unreviewed). Not a security issue, but the main safety limitation. Addressed by Phase B (data) and P3 (models), not by more regex.
