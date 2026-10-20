import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.agents import ml_classifier
from app.agents.ml_classifier import ArtifactIntegrityError, TFIDFClassifier, verify_artifact

MODELS = Path(__file__).resolve().parent.parent / "models"


@unittest.skipUnless((MODELS / "tfidf_logreg.pkl").exists(), "model artifacts not present")
class ArtifactIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for name in ("tfidf_vectorizer.pkl", "tfidf_logreg.pkl", "manifest.json"):
            shutil.copy(MODELS / name, self.dir / name)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_untouched_artifacts_load(self):
        self.assertTrue(TFIDFClassifier(self.dir).available)

    def test_tampered_artifact_is_never_unpickled(self):
        path = self.dir / "tfidf_logreg.pkl"
        path.write_bytes(path.read_bytes() + b"\x00")
        with mock.patch.object(ml_classifier.pickle, "load") as load:
            clf = TFIDFClassifier(self.dir)
        self.assertFalse(clf.available)
        load.assert_not_called()

    def test_missing_manifest_refuses(self):
        (self.dir / "manifest.json").unlink()
        with self.assertRaises(ArtifactIntegrityError):
            verify_artifact(self.dir, "tfidf_logreg.pkl")

    def test_unlisted_file_refuses(self):
        manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        del manifest["artifacts"]["tfidf_logreg.pkl"]
        (self.dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ArtifactIntegrityError):
            verify_artifact(self.dir, "tfidf_logreg.pkl")

    def test_path_escape_refuses(self):
        with self.assertRaises(ArtifactIntegrityError):
            verify_artifact(self.dir, "../tfidf_logreg.pkl")


if __name__ == "__main__":
    unittest.main()
