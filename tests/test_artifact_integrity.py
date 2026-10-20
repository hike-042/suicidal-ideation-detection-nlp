import hashlib
import json
import pickle
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app import artifact_integrity as ai
from app.agents import ml_classifier
from app.agents.ml_classifier import TFIDFClassifier

ROOT = ai.REPO_ROOT


class ReadVerifiedTests(unittest.TestCase):
    """Uses a scratch dir inside the repo (keys are repo-relative) and a temp manifest."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=ROOT / "outputs"))
        self.manifest = self.dir / "trusted.json"
        self.artifact = self.dir / "obj.pkl"
        self.artifact.write_bytes(pickle.dumps({"ok": 1}))
        candidates = self.dir / "candidates.json"
        ai.record_candidates([self.artifact], produced_by="test", candidates=candidates)
        ai.approve_artifact(self.artifact, approved_by="test", candidates=candidates, manifest=self.manifest)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_listed_unmodified_artifact_returns_its_bytes(self):
        data = ai.read_verified(self.artifact, manifest=self.manifest)
        self.assertEqual(pickle.loads(data), {"ok": 1})

    def test_tampered_artifact_refused(self):
        self.artifact.write_bytes(self.artifact.read_bytes() + b"\x00")
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.read_verified(self.artifact, manifest=self.manifest)

    def test_unlisted_artifact_refused(self):
        other = self.dir / "other.pkl"
        other.write_bytes(pickle.dumps(1))
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.read_verified(other, manifest=self.manifest)

    def test_missing_manifest_refused(self):
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.read_verified(self.artifact, manifest=self.dir / "nope.json")

    def test_path_outside_repo_refused(self):
        outside = Path(tempfile.mkdtemp()) / "x.pkl"
        outside.write_bytes(b"x")
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.read_verified(outside, manifest=self.manifest)

    def test_forged_manifest_next_to_artifact_is_ignored(self):
        # An attacker who can write into the artifact folder plants a matching manifest there.
        evil = self.dir / "evil.pkl"
        evil.write_bytes(b"cos\nsystem\n(S'echo pwned'\ntR.")
        forged = {"artifacts": {ai._key(evil): {"sha256": hashlib.sha256(evil.read_bytes()).hexdigest()}}}
        (self.dir / "manifest.json").write_text(json.dumps(forged), encoding="utf-8")
        with self.assertRaises(ai.ArtifactIntegrityError):
            ai.read_verified(evil, manifest=self.manifest)  # only the trusted manifest counts


class TrustedManifestTests(unittest.TestCase):
    def test_trusted_manifest_lives_in_code_tree_not_models(self):
        self.assertEqual(ai.TRUSTED_MANIFEST.parent, ROOT / "app")


@unittest.skipUnless((ROOT / "models" / "tfidf_logreg.pkl").exists(), "model artifacts not present")
class ClassifierLoadTests(unittest.TestCase):
    def test_real_artifacts_load(self):
        self.assertTrue(TFIDFClassifier().available)

    def test_tampered_artifact_never_reaches_pickle(self):
        tmp = Path(tempfile.mkdtemp(dir=ROOT / "outputs"))
        try:
            for name in ("tfidf_vectorizer.pkl", "tfidf_logreg.pkl"):
                shutil.copy(ROOT / "models" / name, tmp / name)
            (tmp / "tfidf_logreg.pkl").write_bytes((tmp / "tfidf_logreg.pkl").read_bytes() + b"\x00")
            with mock.patch.object(ml_classifier.pickle, "loads") as loads:
                clf = TFIDFClassifier(tmp)
            self.assertFalse(clf.available)
            loads.assert_not_called()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TorchWeightsOnlyTests(unittest.TestCase):
    def test_deep_learning_load_uses_weights_only(self):
        src = (ROOT / "src" / "models" / "deep_learning.py").read_text(encoding="utf-8")
        self.assertIn("weights_only=True", src)
        self.assertIn("read_verified(path)", src)


if __name__ == "__main__":
    unittest.main()
