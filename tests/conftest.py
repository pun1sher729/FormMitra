from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path


_TMP_DIR = tempfile.mkdtemp(prefix="formmitra-tests-")
TEST_DB = Path(_TMP_DIR) / "test-formmitra.sqlite3"
os.environ["DATABASE_URL"] = f"sqlite:///{TEST_DB.as_posix()}"
os.environ["FORMMITRA_SKIP_DOTENV"] = "1"
os.environ["RAG_AGENT_ENABLED"] = "false"
# Most suites check the full official form; test_simple_form covers the demo.
os.environ["FORM_TEMPLATE"] = "eci"
# Most suites assert English wording; test_language covers the default.
os.environ["DEFAULT_REPLY_STYLE"] = "english"
# Suites drive the model path; test_form_agent covers the fast path.
os.environ["FORM_AGENT_FAST_PATH"] = "false"
os.environ.pop("SARVAM_API_KEY", None)


def pytest_sessionstart() -> None:
    TEST_DB.unlink(missing_ok=True)


def pytest_sessionfinish() -> None:
    shutil.rmtree(_TMP_DIR, ignore_errors=True)
