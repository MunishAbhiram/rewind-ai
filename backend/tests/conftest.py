"""Shared test setup: temporary data folders (real history is never touched) and one app for all tests."""
import os
import sys
import tempfile
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(Path(__file__).parent))
_tmp = tempfile.mkdtemp(prefix="rewind_test_")
os.environ["REWIND_UPLOADS_DIR"] = f"{_tmp}/uploads"
os.environ["REWIND_OUTPUTS_DIR"] = f"{_tmp}/outputs"


@pytest.fixture(scope="session")
def client():
    from app import create_app
    app = create_app(start_background=False)
    app.testing = True
    return app.test_client()
