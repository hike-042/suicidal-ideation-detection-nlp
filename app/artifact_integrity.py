"""
Integrity checks for serialized model artifacts (pickle, joblib, torch).

What this does and does not guarantee
-------------------------------------
read_verified() proves an artifact's bytes match a hash a human approved.
It does NOT prove the artifact is safe to deserialize: pickle, joblib and
torch (without weights_only) can execute code on load, so a malicious file
whose hash was approved would still run. That residual risk is tracked in
docs/KNOWN_RISKS.md and is removed only by migrating to a non-executing
format (ONNX, skops, plain JSON weights).

Trust model
-----------
- TRUSTED_MANIFEST (app/model_manifest.json) lives in the code tree. It only
  helps while the code tree and its review process are trusted: anyone who
  can change both an artifact and this file defeats the check.
- Training code calls record_candidates(), which writes to an UNTRUSTED
  candidates file (data/state/, gitignored). Nothing produced at runtime
  (retraining, feedback, uploads, downloads) is ever trusted automatically.
- A human promotes a candidate with `python -m scripts.approve_artifacts`
  (the only caller of approve_artifact); the manifest change is a git diff.
- read_verified() hashes and returns the exact bytes the caller then
  deserializes, so a file swapped after the check cannot be loaded.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRUSTED_MANIFEST = Path(__file__).resolve().parent / "model_manifest.json"
CANDIDATES = REPO_ROOT / "data" / "state" / "artifact_candidates.json"

ALGORITHM = "sha256"
_DIGEST = re.compile(r"^[0-9a-f]{64}$")


class ArtifactIntegrityError(RuntimeError):
    """An artifact failed verification and must not be deserialized."""


def _key(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise ArtifactIntegrityError(f"{resolved} is outside the repository") from exc


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load(path: Path, *, required: bool) -> dict:
    if not path.exists():
        if required:
            raise ArtifactIntegrityError(f"manifest {path} not found")
        return {"artifacts": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validated_digest(entry: dict | None, key: str) -> str:
    if not entry:
        raise ArtifactIntegrityError(f"{key} is not listed in the trusted manifest")
    if entry.get("algorithm", ALGORITHM) != ALGORITHM:
        raise ArtifactIntegrityError(f"{key}: unsupported algorithm {entry.get('algorithm')!r}")
    digest = entry.get("sha256", "")
    if not isinstance(digest, str) or not _DIGEST.match(digest):
        raise ArtifactIntegrityError(f"{key}: malformed sha256 digest in manifest")
    return digest


def read_verified(path: str | Path, manifest: Path = TRUSTED_MANIFEST) -> bytes:
    """Return the file's bytes if they match the approved entry; raise otherwise."""
    key = _key(Path(path))
    expected = _validated_digest(_load(manifest, required=True).get("artifacts", {}).get(key), key)
    data = Path(path).read_bytes()
    actual = _sha256(data)
    if actual != expected:
        raise ArtifactIntegrityError(f"{key}: sha256 mismatch (expected {expected}, got {actual})")
    return data


def record_candidates(paths: list[str | Path], produced_by: str, candidates: Path = CANDIDATES) -> None:
    """Record freshly produced artifacts as UNTRUSTED candidates awaiting human approval."""
    data = _load(candidates, required=False)
    for p in paths:
        data.setdefault("artifacts", {})[_key(Path(p))] = {
            "algorithm": ALGORITHM,
            "sha256": _sha256(Path(p).read_bytes()),
            "produced_by": produced_by,
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    _save(candidates, data)


def approve_artifact(path: str | Path, approved_by: str, candidates: Path = CANDIDATES,
                     manifest: Path = TRUSTED_MANIFEST) -> dict:
    """
    Promote one candidate into the trusted manifest. Call only from
    scripts/approve_artifacts.py, after a human has reviewed the artifact.
    Refuses if there is no candidate or the file changed since it was recorded.
    """
    if not approved_by.strip():
        raise ValueError("approved_by is required")
    key = _key(Path(path))
    candidate = _load(candidates, required=False).get("artifacts", {}).get(key)
    if not candidate:
        raise ArtifactIntegrityError(f"{key} has no recorded candidate; retrain or record it first")
    expected = _validated_digest(candidate, key)
    actual = _sha256(Path(path).read_bytes())
    if actual != expected:
        raise ArtifactIntegrityError(f"{key} changed since it was recorded (expected {expected}, got {actual})")
    entry = {
        "algorithm": ALGORITHM,
        "sha256": actual,
        "produced_by": candidate.get("produced_by", "unknown"),
        "recorded_at": candidate.get("recorded_at"),
        "approved_by": approved_by.strip(),
        "approved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    data = _load(manifest, required=False)
    data.setdefault("artifacts", {})[key] = entry
    _save(manifest, data)
    return entry
