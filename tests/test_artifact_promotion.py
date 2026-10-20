import hashlib
import json
import pickle
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import artifact_integrity as ai
from app.agents import ml_classifier
from app.agents.ml_classifier import TFIDFClassifier

ROOT = ai.REPO_ROOT


class _Scratch(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=ROOT / "outputs"))
        self.trusted = self.dir / "trusted.json"
        self.trusted.write_text(json.dumps({"artifacts": {}}), encoding="utf-8")
        self.candidates = self.dir / "candidates.json"
        self.artifact = self.dir / "model.pkl"
        self.artifact.write_bytes(pickle.dumps({"w": [1, 2]}))

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def _entry(self, **over) -> None:
        entry = {"algorithm": "sha256", "sha256": hashlib.sha256(self.artifact.read_bytes()).hexdigest(), **over}
        self.trusted.write_text(json.dumps({"artifacts": {ai._key(self.artifact): entry}}), encoding="utf-8")


class ManifestFormatTests(_Scratch):
    def test_valid_entry_accepted(self):
        self._entry()
        self.assertTrue(ai.read_verified(self.artifact, manifest=self.trusted))

    def test_wrong_algorithm_rejected(self):
        self._entry(algorithm="md5")
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.read_verified(self.artifact, manifest=self.trusted)

    def test_malformed_digest_rejected(self):
        for bad in ("ABC", "g" * 64, hashlib.sha256(b"x").hexdigest().upper(), ""):
            with self.subTest(bad=bad):
                self._entry(sha256=bad)
                with self.assertRaises(ai.ArtifactIntegrityError):
                    ai.read_verified(self.artifact, manifest=self.trusted)


class PromotionTests(_Scratch):
    def test_recording_candidates_never_touches_trusted_manifest(self):
        before = self.trusted.read_bytes()
        ai.record_candidates([self.artifact], produced_by="test", candidates=self.candidates)
        self.assertEqual(self.trusted.read_bytes(), before)
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.read_verified(self.artifact, manifest=self.trusted)  # candidate alone is not trusted

    def test_approval_promotes_matching_candidate(self):
        ai.record_candidates([self.artifact], produced_by="test", candidates=self.candidates)
        ai.approve_artifact(self.artifact, approved_by="rv01", candidates=self.candidates, manifest=self.trusted)
        entry = json.loads(self.trusted.read_text(encoding="utf-8"))["artifacts"][ai._key(self.artifact)]
        self.assertEqual(entry["approved_by"], "rv01")
        self.assertEqual(entry["algorithm"], "sha256")
        self.assertTrue(ai.read_verified(self.artifact, manifest=self.trusted))

    def test_approval_refused_when_file_changed_after_recording(self):
        ai.record_candidates([self.artifact], produced_by="test", candidates=self.candidates)
        self.artifact.write_bytes(self.artifact.read_bytes() + b"\x00")
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.approve_artifact(self.artifact, approved_by="rv01", candidates=self.candidates, manifest=self.trusted)

    def test_approval_refused_without_candidate(self):
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.approve_artifact(self.artifact, approved_by="rv01", candidates=self.candidates, manifest=self.trusted)

    def test_approval_requires_reviewer(self):
        ai.record_candidates([self.artifact], produced_by="test", candidates=self.candidates)
        with self.assertRaises(ValueError):
            ai.approve_artifact(self.artifact, approved_by="", candidates=self.candidates, manifest=self.trusted)


class NoAutomaticPromotionTests(unittest.TestCase):
    def test_only_the_approval_script_promotes(self):
        callers = []
        for path in ROOT.rglob("*.py"):
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith(("node_modules/", ".git/", "tests/")) or rel == "app/artifact_integrity.py":
                continue
            if re.search(r"\bapprove_artifact\(", path.read_text(encoding="utf-8", errors="ignore")):
                callers.append(rel)
        self.assertEqual(callers, ["scripts/approve_artifacts.py"])

    def test_candidates_file_is_outside_code_tree_and_ignored(self):
        self.assertNotEqual(ai.CANDIDATES.parent, ai.TRUSTED_MANIFEST.parent)
        self.assertIn("data/state", ai.CANDIDATES.as_posix())


@unittest.skipUnless((ROOT / "models" / "tfidf_logreg.pkl").exists(), "model artifacts not present")
class UnlistedNeverDeserializedTests(unittest.TestCase):
    def test_unlisted_copy_never_reaches_pickle(self):
        tmp = Path(tempfile.mkdtemp(dir=ROOT / "outputs"))
        try:
            for name in ("tfidf_vectorizer.pkl", "tfidf_logreg.pkl"):
                shutil.copy(ROOT / "models" / name, tmp / name)  # identical bytes, but a path the manifest does not list
            with mock.patch.object(ml_classifier.pickle, "loads") as loads:
                self.assertFalse(TFIDFClassifier(tmp).available)
            loads.assert_not_called()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
