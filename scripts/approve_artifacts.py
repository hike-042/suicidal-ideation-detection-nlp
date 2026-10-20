"""
Promote reviewed model artifacts into the trusted manifest (human step).

    python -m scripts.approve_artifacts --reviewer rv01 models/tfidf_logreg.pkl [more paths]

Only promotes files that training recorded as candidates and that have not
changed since. Review the artifact's provenance first, then commit
app/model_manifest.json so the approval itself is reviewed.

Approval establishes "a human vouched for these bytes", not "these bytes are
safe to unpickle" (see docs/KNOWN_RISKS.md).
"""

from __future__ import annotations

import argparse
import sys

from app.artifact_integrity import ArtifactIntegrityError, approve_artifact


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reviewer", required=True, help="Pseudonymous reviewer id, e.g. initials + number.")
    parser.add_argument("paths", nargs="+")
    args = parser.parse_args()

    failed = 0
    for path in args.paths:
        try:
            entry = approve_artifact(path, approved_by=args.reviewer)
            print(f"APPROVED {path}  sha256={entry['sha256'][:16]}...  produced_by={entry['produced_by']}")
        except (ArtifactIntegrityError, ValueError, OSError) as exc:
            failed += 1
            print(f"REFUSED  {path}: {exc}")
    if not failed:
        print("Now commit app/model_manifest.json so the approval is reviewed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
