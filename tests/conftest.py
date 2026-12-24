"""What to do on a computer without the data that we can't publish: skip those tests, and say so."""

from pathlib import Path

import pytest

DATA = Path("data")
# These files read their data as soon as pytest imports them, so they can't even be collected without it.
NEEDS = {"test_event.py": ["anp"], "test_thrust.py": ["anp"], "test_reference.py": ["anp", "doc29"]}

collect_ignore = [name for name, folders in NEEDS.items() if any(not (DATA / folder).is_dir() for folder in folders)]


def pytest_report_header():
    if collect_ignore:
        return f"WITHOUT THE DATA of EASA and ECAC: not even looking at {', '.join(collect_ignore)}"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Skip a test that misses a whole data folder. A missing file in a folder that exists is still an error."""
    try:
        return (yield)
    except FileNotFoundError as error:
        parts = Path(str(error.filename)).parts
        if len(parts) > 2 and parts[0] == str(DATA) and not Path(*parts[:2]).is_dir():
            pytest.skip(f"needs {parts[0]}/{parts[1]}")
        raise
