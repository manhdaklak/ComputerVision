"""Filesystem locations used by tests."""

from pathlib import Path

TESTS_DIR = Path(__file__).parent
TEST_PIPELINES_DIR = TESTS_DIR / "data" / "pipelines"
SHIPPED_PIPELINES_DIR = TESTS_DIR.parent / "config" / "pipelines"
# Deliberately absent: tests that need models create them in a temporary folder.
NO_MODELS_DIR = TESTS_DIR / "data" / "no-models"
