"""Pytest configuration for real_artifacts - requires explicit opt-in.

This conftest makes collection fail with a clear error unless
ALLOW_REAL_ARTIFACTS=1 is set in the environment.
"""

import os
import pytest


def pytest_collection(session):
    """Check for ALLOW_REAL_ARTIFACTS before collecting real_artifacts tests."""
    if os.environ.get("ALLOW_REAL_ARTIFACTS") != "1":
        raise RuntimeError(
            "tests/real_artifacts requires explicit opt-in: "
            "set ALLOW_REAL_ARTIFACTS=1 to run these tests"
        )


# Also add a hook to prevent any test execution without the flag
def pytest_runtest_setup(item):
    """Fail test setup if ALLOW_REAL_ARTIFACTS is not set."""
    if os.environ.get("ALLOW_REAL_ARTIFACTS") != "1":
        pytest.fail(
            "tests/real_artifacts requires explicit opt-in: "
            "set ALLOW_REAL_ARTIFACTS=1 to run these tests",
            pytrace=False,
        )