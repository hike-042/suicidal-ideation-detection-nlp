import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class DeploymentConfigTests(unittest.TestCase):
    """The container is the only supported backend runtime (docs/DEPLOYMENT.md)."""

    def test_no_serverless_python_backend_config(self):
        for name in ("vercel.json", "api/index.py", "netlify.toml", "serverless.yml"):
            with self.subTest(name=name):
                self.assertFalse((ROOT / name).exists(), f"{name} would route inference to a different runtime")

    def test_runtime_requirements_have_no_cloud_ai_sdk(self):
        reqs = (ROOT / "requirements-runtime.txt").read_text(encoding="utf-8").lower()
        for sdk in ("anthropic", "openai", "cohere", "google-generativeai", "mistralai"):
            self.assertNotIn(sdk, reqs)

    def test_dockerfile_copies_everything_the_server_imports(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        copied = re.findall(r"^COPY\s+(\S+)\s+", dockerfile, flags=re.M)
        for src in copied:
            self.assertTrue((ROOT / src).exists(), f"Dockerfile copies missing path {src}")
        self.assertIn("app.main:app", dockerfile)
        # Every non-stdlib project module the server imports must be inside a copied path.
        for module in ("app", "src/data/generation_lexicon.py"):
            self.assertTrue(any(src.rstrip("/") == module for src in copied), f"{module} not copied")


if __name__ == "__main__":
    unittest.main()
