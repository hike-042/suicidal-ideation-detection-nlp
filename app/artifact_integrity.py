"""
Integrity checks for serialized model artifacts (pickle, joblib, torch).

All three formats can execute code when loaded, so nothing is deserialized
unless its SHA-256 matches the trusted manifest.

Trust anchor: app/model_manifest.json lives in the code tree, not next to
the artifacts. Whoever can drop a file into models/ or outputs/ cannot also
vouch for it; changing a hash is a code change that shows up in review.

read_verified() hashes and returns the same bytes the caller then
deserializes, so a file swapped after the check cannot be loaded.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRUSTED_MANIFEST = Path(__file__).resolve().parent / "model_manifest.json"


class ArtifactIntegrityError(RuntimeError):
    """An artifact failed verification and must not be deserialized."""


def _key(path: Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError as exc:
        raise ArtifactIntegrityError(f"{resolved} is outside the repository") from exc


def _load_manifest(manifest: Path) -> dict:
    if not manifest.exists():
        raise ArtifactIntegrityError(f"trusted manifest {manifest} not found")
    return json.loads(manifest.read_text(encoding="utf-8"))


def read_verified(path: str | Path, manifest: Path = TRUSTED_MANIFEST) -> bytes:
    """Return the file's bytes if they match the manifest entry; raise otherwise."""
    key = _key(Path(path))
    entry = _load_manifest(manifest).get("artifacts", {}).get(key)
    if not entry:
        raise ArtifactIntegrityError(f"{key} is not listed in the trusted manifest")
    data = Path(path).read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != entry.get("sha256"):
        raise ArtifactIntegrityError(f"{key}: sha256 mismatch (expected {entry.get('sha256')}, got {actual})")
    return data


def record_artifacts(paths: list[str | Path], produced_by: str, manifest: Path = TRUSTED_MANIFEST) -> None:
    """Record hashes of artifacts you just produced locally. Commit the manifest so the change is reviewed."""
    data = _load_manifest(manifest) if manifest.exists() else {"artifacts": {}}
    for p in paths:
        data.setdefault("artifacts", {})[_key(Path(p))] = {
            "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest(),
            "produced_by": produced_by,
            "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    manifest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
