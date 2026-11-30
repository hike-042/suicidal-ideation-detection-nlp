import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _import_app(**env: str) -> subprocess.CompletedProcess:
    full_env = {**os.environ, **env}
    return subprocess.run([sys.executable, "-c", "import app.main"], cwd=ROOT, env=full_env,
                          capture_output=True, text=True)


class WorkerConfigTests(unittest.TestCase):
    """Rate-limit counters and the feedback file lock are per process, so >1 worker is refused."""

    def test_single_worker_starts(self):
        self.assertEqual(_import_app(WEB_CONCURRENCY="1").returncode, 0)

    def test_multiple_workers_refused(self):
        result = _import_app(WEB_CONCURRENCY="2")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("single worker", result.stderr)

    def test_dockerfile_defaults_to_one_worker(self):
        dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertIn("WEB_CONCURRENCY=1", dockerfile)
        self.assertNotIn("--workers", dockerfile)  # uvicorn reads WEB_CONCURRENCY itself


if __name__ == "__main__":
    unittest.main()
