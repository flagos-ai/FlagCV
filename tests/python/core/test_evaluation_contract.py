# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Exercise selection, observation and profiling through the public pytest CLI."""

import json
from pathlib import Path

import pytest

from workloads.image_cases import cases

pytest_plugins = ["pytester"]
ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def suite(pytester, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.delenv("GEMS_VENDOR", raising=False)
    pytester.makeini("[pytest]\naddopts = --device cpu")
    reference = pytester.mkdir("reference")
    (reference / "__init__.py").write_text((ROOT / "reference/__init__.py").read_text())
    pytester.makeconftest(
        (ROOT / "conftest.py").read_text()
        + "\nfrom reference import _DEFAULT_REFERENCES\n"
        + '_DEFAULT_REFERENCES["add"] = lambda value: value + 1\n'
        + '_DEFAULT_REFERENCES["subtract"] = lambda value: value - 1\n'
    )
    return pytester


def test_reference_mode_observes_each_case(suite):
    suite.makepyfile(
        """
import pytest
@pytest.mark.add
@pytest.mark.parametrize("call", [True, False])
def test_probe(candidate, call):
    if call:
        assert candidate(1) == 2
"""
    )
    suite.runpytest_subprocess(
        "--ref-as-candidate", "--record", "json", "--output", "out.json"
    ).assert_outcomes(passed=1, failed=1)
    rows = list(json.loads((suite.path / "out.json").read_text()).values())
    assert [row["reference_candidate_calls"] for row in rows] == [1, 0]


@pytest.mark.parametrize("mode", ["reference", "override"])
def test_dispatches_by_operator(suite, mode):
    suite.makepyfile(
        """
import pytest
@pytest.mark.add
def test_add(candidate): assert candidate(4) == 5
@pytest.mark.subtract
def test_subtract(candidate): assert candidate(4) == 3
"""
    )
    if mode == "reference":
        options = ["--ref-as-candidate"]
    else:
        suite.makepyfile(
            implementations="def add(v): return v + 1\ndef subtract(v): return v - 1\n"
        )
        options = [
            "--override",
            "add:implementations.py",
            "--override",
            "subtract:implementations.py",
        ]
    suite.runpytest_subprocess(
        *options, "--record", "json", "--output", "out.json"
    ).assert_outcomes(passed=2)
    rows = json.loads((suite.path / "out.json").read_text()).values()
    assert {tuple(row["candidate_calls"].items()) for row in rows} == {
        (("flagcv.add", 1),),
        (("flagcv.subtract", 1),),
    }


@pytest.mark.parametrize(
    "options",
    [
        ["--dummy-report", "out.json"],
        ["--builtin", "--ref-as-candidate"],
        ["--case-id", "missing"],
        ["--case-id", "same", "--case-id", "same"],
        ["--profile-only", "--list-cases"],
    ],
)
def test_invalid_options_are_usage_errors(suite, options):
    suite.makepyfile("import pytest\n@pytest.mark.add\ndef test_probe(): pass\n")
    assert suite.runpytest_subprocess(*options).ret == pytest.ExitCode.USAGE_ERROR


@pytest.mark.parametrize("after", ["skip", "xfail"])
def test_dummy_post_call_skip_is_failure(suite, after):
    suite.makepyfile(
        """
import pytest
@pytest.mark.add
def test_probe(candidate):
    try:
        candidate(1)
    except Exception:
        pytest.AFTER("after invocation")
""".replace(
            "AFTER", after
        )
    )
    result = suite.runpytest_subprocess(
        "--dummy-candidate", "add", "--dummy-report", "dummy.json"
    )
    assert result.ret != 0


def test_dummy_bypass_is_failure(suite):
    suite.makepyfile(
        "import pytest\n@pytest.mark.add\ndef test_probe(candidate): pass\n"
    )
    suite.runpytest_subprocess("--dummy-candidate", "add").assert_outcomes(failed=1)


BENCHMARK_SOURCE = """
import pytest
from benchmark.python.runner import run
@pytest.mark.add
def test_add_benchmark(request, pytestconfig):
    run(request, pytestconfig, op_name="add", make_inputs=lambda *a: (1,))
"""


def benchmark_file(suite, suffix=""):
    directory = suite.path / "benchmark" / "python"
    directory.mkdir(parents=True)
    (directory / "test_add_benchmark.py").write_text(BENCHMARK_SOURCE + suffix)
    return "benchmark/python/test_add_benchmark.py"


def test_dummy_benchmark_uses_shared_cases(suite):
    filename = benchmark_file(suite)
    suite.runpytest_subprocess(
        filename, "--dummy-candidate", "add", "--dummy-report", "dummy.json"
    ).assert_outcomes(passed=1)
    data = json.loads((suite.path / "dummy.json").read_text())
    records = data["records"]
    assert [r["case_id"] for r in records] == [c["case_id"] for c in cases("add")]
    assert all(r["status"] == "REACHED" for r in records)


def test_case_selection_is_independent_of_baseline(suite):
    filename = benchmark_file(suite)
    selected = cases("add")[0]["case_id"]
    suite.runpytest_subprocess(
        filename,
        "--dummy-candidate",
        "add",
        "--case-id",
        selected,
        "--dummy-report",
        "dummy.json",
    ).assert_outcomes(passed=1)
    records = json.loads((suite.path / "dummy.json").read_text())["records"]
    assert [r["case_id"] for r in records] == [selected]


def test_list_cases_contains_full_configuration(suite):
    filename = benchmark_file(suite)
    suite.runpytest_subprocess(
        filename, "--list-cases", "--record", "json", "--output", "cases.json"
    ).assert_outcomes(passed=1)
    rows = json.loads((suite.path / "cases.json").read_text())["benchmarks"][0]["cases"]
    assert [r["case_id"] for r in rows] == [c["case_id"] for c in cases("add")]
    assert all(r["config"]["dtype"] == c["dtype"] for r, c in zip(rows, cases("add")))


@pytest.mark.parametrize("broken", [False, True])
def test_profile_warmup_outside_scope_and_cleanup(suite, broken):
    filename = benchmark_file(
        suite,
        """
from contextlib import contextmanager
from pathlib import Path
import torch

def log(text):
    with Path("events").open("a") as out: out.write(text + "\\n")

@pytest.fixture(autouse=True)
def setup(monkeypatch):
    import benchmark.python.runner as runner
    original = runner._profile
    def profile(config, key, candidate, build):
        original(config, key, candidate, lambda: (torch.empty(1),))
    monkeypatch.setattr(runner, "_profile", profile)
""",
    )
    suite.makepyfile(
        implementation="""
from pathlib import Path
def add(value):
    with Path("events").open("a") as out: out.write("call\\n")
    return value
"""
    )
    with (suite.path / "conftest.py").open("a") as file:
        file.write(
            """
from contextlib import contextmanager
from pathlib import Path
@contextmanager
def capture():
    with Path("events").open("a") as out: out.write("enter\\n")
    try:
        yield
        BROKEN
    finally:
        with Path("events").open("a") as out: out.write("exit\\n")
def pytest_flaggems_profile_scope(backend, case_id): return capture()
""".replace(
                "BROKEN", 'raise RuntimeError("capture failed")' if broken else "pass"
            )
        )
    result = suite.runpytest_subprocess(
        filename,
        "--override",
        "add:implementation.py",
        "--profile-only",
        "--case-id",
        cases("add")[0]["case_id"],
        "--profile-warmup",
        "2",
        "--profile-iterations",
        "1",
    )
    result.assert_outcomes(**({"failed": 1} if broken else {"passed": 1}))
    assert (suite.path / "events").read_text().splitlines() == [
        "call",
        "call",
        "enter",
        "call",
        "exit",
    ]
