# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest contract for FlagCV correctness and benchmark evaluation."""

import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import pytest

from benchmark.protocol import PROFILES
from benchmark.report import METRICS, benchmark_table
from reference import get_reference
from runtime import resolve_device
from workloads.core import python_cases
from workloads.imgproc import benchmark_cases as installed_benchmark_cases
from workloads.imgproc import DEPTHS, core_cases, operator_for, representative_cases

pytest_plugins = ("tests.python.common.installed_imgproc",)

_ROOT = Path(__file__).resolve().parent
OPERATORS = tuple(
    sorted(
        path.stem
        for path in (_ROOT / "reference" / "opencv").glob("*.py")
        if not path.stem.startswith("_")
    )
)


MARKED_OPERATORS = frozenset(OPERATORS) | representative_cases().keys()


def _test_operator(item):
    matches = {mark.name for mark in item.iter_markers()} & MARKED_OPERATORS
    if len(matches) > 1:
        raise pytest.UsageError(f"Multiple operator markers on {item.nodeid}")
    if matches:
        return next(iter(matches))
    if len(OPERATORS) == 1:
        return OPERATORS[0]
    return None


class DummyReached(Exception):
    """A candidate invocation probe, carrying no numerical result."""


class ProfileHooks:
    @pytest.hookspec(firstresult=True)
    def pytest_flaggems_profile_scope(self, backend, case_id):
        """Return a capture context after preparation and warmup."""


def pytest_addhooks(pluginmanager):
    pluginmanager.add_hookspecs(ProfileHooks)


def pytest_addoption(parser):
    group = parser.getgroup("FlagCV evaluation")
    group.addoption(
        "--device",
        default=None,
        help="Optional device override; otherwise detect via GEMS_VENDOR/runtime",
    )
    group.addoption("--imgproc-suite", choices=("core",),
                    help="Select only the single-image Imgproc Core suite")
    group.addoption(
        "--level", choices=("core", "comprehensive"), default=None,
        help="Select curated cases or the full inventory (benchmark default)",
    )
    group.addoption("--mode", choices=("kernel",), default="kernel",
                    help="Measure device Event latency without Graph replay")
    group.addoption("--quick", action="store_true",
                    help="Run one case per marked operator")
    group.addoption("--first-parameter-only", action="store_true",
                    help="Keep the first parameter set per test function and operator")
    group.addoption("--preflight-only", action="store_true",
                    help="Check benchmark outputs without timing")
    group.addoption(
        "--override", action="append", default=[], metavar="OP:FILE[:FUNCTION]"
    )
    group.addoption("--dummy-candidate", choices=OPERATORS)
    group.addoption("--dummy-report", type=Path)
    group.addoption(
        "--builtin", action="store_true", help="Use in-tree kernels (default)"
    )
    group.addoption("--ref-as-candidate", action="store_true")
    group.addoption(
        "--list-cases", action="store_true",
        help="Write the benchmark inventory to JSON without running kernels",
    )
    group.addoption("--profile-only", action="store_true",
                    help="Profile one Core or extended workload selected by --case-id")
    group.addoption("--profile-warmup", type=int, default=10)
    group.addoption("--profile-iterations", type=int, default=1)
    group.addoption("--case-id", action="append", default=[],
                    help="Select a benchmark case by current or legacy ID (repeatable)")
    group.addoption("--metrics", action="append", choices=tuple(METRICS),
                    help="Table metric to display (repeatable)")
    group.addoption("--dtypes", action="append", choices=DEPTHS,
                    help="Benchmark input dtype to include (repeatable)")
    group.addoption(
        "--record", choices=["none", "log", "json"], default="none",
        help="Print benchmark tables by default, log JSON or save a JSON report",
    )
    group.addoption("--output", type=Path,
                    help="JSON path for --list-cases or --record json")
    group.addoption(
        "--baseline", choices=("auto", "opencv-cuda", "none"), default="auto",
        help="Select a native comparator automatically or disable it with none",
    )
    group.addoption("--benchmark-profile", choices=tuple(PROFILES), default="default",
                    help="Python timing preset: default 25 ms, long 1000 ms warmup")
    group.addoption("--warmup", type=int, help="Python warmup in milliseconds")
    group.addoption(
        "--iter", type=int, help="Python measurement budget in milliseconds"
    )
    group.addoption(
        "--base-data", type=Path, help="External NVIDIA baseline collected by Optest"
    )
    group.addoption(
        "--target-profile",
        type=Path,
        help="Measured target resource data by stable case ID",
    )
    group.addoption("--ref", choices=("cpu",), help="Use the OpenCV CPU reference")
    group.addoption(
        "--collect-marks", type=Path, help="Record collected operator marks for Optest"
    )
    group.addoption("--benchmark-samples", type=int,
                    help="Override the timing preset's paired sample count")
    group.addoption("--reference", metavar="FILE:FUNCTION", help="Independent oracle")


def pytest_configure(config):
    def enabled(name):
        return bool(config.getoption(name))

    modes = ("override", "builtin", "dummy_candidate", "ref_as_candidate", "list_cases")
    # Discovery must not select a candidate or require device execution.
    if not any(enabled(mode) for mode in modes):
        config.option.builtin = True
    if sum(enabled(mode) for mode in modes) > 1:
        raise pytest.UsageError(
            "Choose one of --override, --builtin, --dummy-candidate, "
            "--ref-as-candidate or --list-cases"
        )
    if enabled("imgproc_suite"):
        if config.option.level == "comprehensive":
            raise pytest.UsageError("--imgproc-suite core requires --level core")
        config.option.level = "core"
    if enabled("preflight_only") and any(
        enabled(name) for name in ("profile_only", "list_cases", "dummy_candidate")
    ):
        raise pytest.UsageError(
            "--preflight-only conflicts with --profile-only, --list-cases "
            "and --dummy-candidate"
        )
    if enabled("dummy_report") and not enabled("dummy_candidate"):
        raise pytest.UsageError("--dummy-report requires --dummy-candidate")
    selected = config.getoption("case_id")
    if len(selected) != len(set(selected)):
        raise pytest.UsageError("Duplicate --case-id values are not allowed")
    if enabled("list_cases") and selected:
        raise pytest.UsageError("--list-cases cannot be combined with --case-id")
    if enabled("profile_only"):
        if any(
            enabled(name)
            for name in ("list_cases", "dummy_candidate", "ref_as_candidate")
        ):
            raise pytest.UsageError(
                "--profile-only cannot be combined with --list-cases, "
                "--dummy-candidate or --ref-as-candidate"
            )
        if len(selected) != 1:
            raise pytest.UsageError("--profile-only requires exactly one --case-id")
        if not (enabled("override") or enabled("builtin")):
            raise pytest.UsageError("--profile-only requires --override or --builtin")
    if (
        config.getoption("profile_warmup") < 0
        or config.getoption("profile_iterations") < 1
    ):
        raise pytest.UsageError(
            "profile warmup must be non-negative and iterations positive"
        )
    if any(
        enabled(name)
        for name in ("dummy_candidate", "ref_as_candidate", "profile_only")
    ):
        if config.option.collectonly or getattr(config.option, "numprocesses", None):
            raise pytest.UsageError(
                "Candidate validation requires execution without xdist"
            )
    if config.getoption("benchmark_samples") is None:
        config.option.benchmark_samples = PROFILES[
            config.getoption("benchmark_profile")
        ].samples
    if config.getoption("benchmark_samples") < 1:
        raise pytest.UsageError("--benchmark-samples must be positive")
    warmup, measure = config.getoption("warmup"), config.getoption("iter")
    if (warmup is not None and warmup < 0) or (measure is not None and measure <= 0):
        raise pytest.UsageError(
            "benchmark warmup must be nonnegative and --iter positive"
        )
    for operator in sorted(MARKED_OPERATORS):
        config.addinivalue_line("markers", f"{operator}: FlagCV operator evaluation")
    config._evaluation = Evaluation(config)
    config.pluginmanager.register(config._evaluation, "flagcv-evaluation")


@lru_cache(maxsize=None)
def _load_callable(path, name):
    spec = importlib.util.spec_from_file_location("_flagcv_evaluation_external", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load Python module from {path!r}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    function = getattr(module, name, None)
    if not callable(function):
        raise ValueError(f"{path!r} does not define callable {name!r}")
    return function


class Evaluation:
    def __init__(self, config):
        self.config = config
        self.calls = 0
        self.timings = 0
        self.active = None
        self.records = []
        self.results = {}
        self.payload = {}
        self.collection_errors = []

    def observe(self, function, source):
        def invoke(*args, **kwargs):
            self.calls += 1
            return function(*args, **kwargs)

        invoke.source = source
        if hasattr(function, "prepare"):
            def prepare(*args):
                prepared = function.prepare(*args)
                observed = self.observe(prepared, source)
                observed.dispatch = getattr(prepared, "dispatch", None)
                observed.execution_boundary = getattr(
                    prepared, "execution_boundary", None
                )
                return observed

            invoke.prepare = prepare
        return invoke

    def probe(self):
        def invoke(*args):
            self.calls += 1
            error = DummyReached("DUMMY_CANDIDATE_REACHED")
            error.owner = self
            raise error

        invoke.source = "dummy"
        return invoke

    def run_probe(self, candidate, build_inputs, nodeid, case_id=None):
        before = self.calls
        record = {
            "operator": self.config.getoption("dummy_candidate"),
            "phase": "benchmark" if case_id else "correctness",
            "nodeid": nodeid,
            "status": "PRE_CALL_ERROR",
            "calls": 0,
            "before_candidate_calls": 0,
            "unexpected_calls": 0,
        }
        if case_id:
            record["case_id"] = case_id
        self.records.append(record)
        invoking = False
        try:
            inputs = build_inputs()
            if self.calls != before:
                pytest.fail("Candidate invoked during input preparation")
            invoking = True
            candidate(*inputs)
        except DummyReached as error:
            if (
                not invoking
                or getattr(error, "owner", None) is not self
                or self.calls <= before
            ):
                record["message"] = "Unobserved dummy signal"
                raise
            record["status"] = "REACHED"
        except BaseException as error:
            if (
                isinstance(error, pytest.skip.Exception)
                and not invoking
                and self.calls == before
            ):
                record["status"] = "SKIP"
                record["message"] = str(error)
                if case_id is not None:
                    return
            elif invoking:
                record["status"] = "POST_CALL_ERROR"
            record["message"] = str(error)
            raise
        else:
            record["status"] = "BYPASSED"
            pytest.fail("Selected case did not invoke the dummy candidate")
        finally:
            record["calls"] = self.calls - before

    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_call(self, item):
        self.calls = 0
        self.timings = 0
        self.active = item.nodeid
        try:
            yield
        finally:
            self.active = None

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_makereport(self, item, call):
        report = (yield).get_result()
        if (
            self.config.getoption("ref_as_candidate")
            and report.when in ("setup", "call")
            and not report.failed
            and (report.when == "call" or report.skipped)
            and not getattr(item, "_reference_declared", False)
        ):
            report.outcome = "failed"
            report.longrepr = "No predefined reference selected for this test"
            if hasattr(report, "wasxfail"):
                del report.wasxfail
        dummy_mode = self.config.getoption("dummy_candidate")
        if (
            dummy_mode
            and (report.failed or report.skipped)
            and not any(record["nodeid"] == item.nodeid for record in self.records)
        ):
            self.records.append(
                {
                    "operator": dummy_mode,
                    "phase": (
                        "benchmark"
                        if (Path(__file__).resolve().parent / "benchmark")
                        in item.path.parents
                        else "correctness"
                    ),
                    "nodeid": item.nodeid,
                    "status": "SKIP" if report.skipped else "PRE_CALL_ERROR",
                    "calls": 0,
                    "before_candidate_calls": 0,
                    "unexpected_calls": 0,
                    "message": str(report.longrepr),
                }
            )
        if (
            dummy_mode
            and report.skipped
            and any(
                record["nodeid"] == item.nodeid and record["status"] == "REACHED"
                for record in self.records
            )
        ):
            report.outcome = "failed"
            report.longrepr = "Dummy candidate signal was followed by skip or xfail"
            if hasattr(report, "wasxfail"):
                del report.wasxfail
            self.records.append(
                {
                    "operator": dummy_mode,
                    "phase": (
                        "benchmark"
                        if (Path(__file__).resolve().parent / "benchmark")
                        in item.path.parents
                        else "correctness"
                    ),
                    "nodeid": item.nodeid,
                    "status": "POST_CALL_ERROR",
                    "calls": 0,
                    "before_candidate_calls": 0,
                    "unexpected_calls": 0,
                    "message": str(report.longrepr),
                }
            )
        if report.when != "call" and not (report.failed or report.skipped):
            return
        operator = getattr(item, "_candidate_operator", None)
        operator_marks = {mark.name for mark in item.iter_markers()} & MARKED_OPERATORS
        if operator:
            operator_marks.add(operator)
        result = {
            "params": getattr(getattr(item, "callspec", None), "params", {}),
            "opname": sorted(operator_marks),
        }
        if report.when != "call":
            result.update(result=report.outcome, reason=str(report.longrepr))
            self.results[item.nodeid] = result
            return
        validating = any(
            self.config.getoption(name)
            for name in (
                "override",
                "builtin",
                "dummy_candidate",
                "ref_as_candidate",
                "profile_only",
            )
        )
        requires_timing = (
            self.config.getoption("ref_as_candidate")
            and not self.config.getoption("preflight_only")
            and (_ROOT / "benchmark") in item.path.parents
        )
        if (
            validating
            and (operator or operator_marks or len(OPERATORS) == 1)
            and report.passed
            and (not self.calls or (requires_timing and not self.timings))
        ):
            report.outcome = "failed"
            report.longrepr = "Selected test did not complete its candidate execution"
        if report.failed:
            for record in self.records:
                if (
                    record["nodeid"] == item.nodeid
                    and record["status"] == "REACHED"
                    and record["phase"] == "correctness"
                ):
                    record["status"] = "POST_CALL_ERROR"
        if operator is None and len(OPERATORS) == 1:
            operator = OPERATORS[0]
        result.update(
            result=report.outcome,
            reason=str(report.longrepr) if report.failed or report.skipped else None,
            candidate_calls={f"flagcv.{operator}": self.calls} if operator else {},
        )
        if self.config.getoption("ref_as_candidate"):
            result.update(
                candidate_source="reference",
                reference_calls=self.calls,
                reference_candidate_calls=self.calls,
            )
        self.results[item.nodeid] = result

    def pytest_terminal_summary(self, terminalreporter):
        if self.config.getoption("record") != "log":
            for line in benchmark_table(self.payload, self.config.getoption("metrics")):
                terminalreporter.write_line(line)

    def pytest_collectreport(self, report):
        if report.failed:
            self.collection_errors.append(str(report.longrepr))

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        config = self.config
        if config.getoption("dummy_candidate"):
            requested = (
                config._flagcv_selected_cases if config.getoption("case_id") else set()
            )
            reached = {
                record["case_id"]
                for record in self.records
                if record["status"] == "REACHED" and "case_id" in record
            }
            unreached = sorted(requested - reached)
            successful = (
                not unreached
                and any(record["status"] == "REACHED" for record in self.records)
                and all(
                    record["status"] in {"REACHED", "SKIP"} for record in self.records
                )
                and session.exitstatus == 0
            )
            status = "PASSED" if successful else "FAILED"
            if not self.records and session.exitstatus in (0, 5):
                status = "NO_CASES"
            elif self.records and all(
                record["status"] == "SKIP" for record in self.records
            ):
                status = "ALL_SKIP"
            if not successful and session.exitstatus in (0, 5):
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
            if unreached:
                reporter = config.pluginmanager.get_plugin("terminalreporter")
                if reporter:
                    reporter.write_line(
                        "FlagCV dummy candidate did not reach selected cases: "
                        + ", ".join(unreached)
                    )
            write_json(
                config.getoption("dummy_report") or Path("dummy-candidate-report.json"),
                {
                    "schema_version": "flaggems.dummy-candidate/v1",
                    "operator": config.getoption("dummy_candidate"),
                    "status": status,
                    "proves": "candidate_invocation_only",
                    "records": self.records,
                    "collection_errors": self.collection_errors,
                },
            )
            return
        if config.getoption("ref_as_candidate") and not any(
            row.get("reference_calls", 0) and row["result"] == "passed"
            for row in self.results.values()
        ):
            if session.exitstatus in (0, 5):
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
        if config.getoption("list_cases"):
            if not self.payload and session.exitstatus in (0, 5):
                session.exitstatus = pytest.ExitCode.TESTS_FAILED
            write_json(
                config.getoption("output") or Path("benchmark_result.json"),
                self.payload,
            )
        elif config.getoption("record") == "json":
            data = dict(self.results)
            data.update(self.payload)
            write_json(
                config.getoption("output")
                or Path(
                    "benchmark_result.json" if self.payload else "accuracy_result.json"
                ),
                data,
            )
        elif config.getoption("record") == "log":
            reporter = config.pluginmanager.get_plugin("terminalreporter")
            if reporter:
                reporter.write_line(
                    json.dumps(self.payload or self.results, default=str)
                )


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


@pytest.fixture(scope="session")
def _candidate_runtime(pytestconfig):
    runtime = resolve_device(pytestconfig.getoption("device"))
    pytestconfig._flagcv_runtime = runtime
    pytestconfig.option.device = runtime.device
    return runtime


@pytest.fixture(scope="session")
def _override_candidates(pytestconfig):
    functions = {}
    for override in pytestconfig.getoption("override"):
        parts = override.replace("=", ":", 1).split(":")
        if len(parts) not in (2, 3) or parts[0] not in OPERATORS or not all(parts):
            raise pytest.UsageError("Expected --override OP:FILE[:FUNCTION]")
        operator, path = parts[:2]
        functions[operator] = _load_callable(
            path, parts[2] if len(parts) == 3 else operator
        )
    return functions


@pytest.fixture
def candidate(request):
    config = request.config
    operator = _test_operator(request.node)
    if operator is None:
        raise pytest.UsageError(f"No operator marker on {request.node.nodeid}")
    request.node._candidate_operator = operator
    runtime = request.getfixturevalue("_candidate_runtime")
    state = config._evaluation
    if config.getoption("dummy_candidate"):
        return state.probe()
    if config.getoption("ref_as_candidate"):
        reference = get_reference(operator, runtime.device)
        request.node._reference_declared = True
        return state.observe(reference, "reference")
    if config.getoption("builtin"):
        from tests.python.common.candidate import candidate_for

        return state.observe(candidate_for(operator, runtime.vendor), "builtin")
    function = request.getfixturevalue("_override_candidates").get(operator)
    if function is None:
        raise pytest.UsageError(f"No --override supplied for {operator!r}")
    return state.observe(function, "override")


@pytest.fixture(scope="session")
def native_reference(request):
    spec = request.config.getoption("reference")
    if spec is None:
        return None
    path, sep, function = spec.rpartition(":")
    if not sep or not path or not function:
        raise pytest.UsageError("Expected --reference FILE:FUNCTION")
    return _load_callable(path, function)


def emit(config, data):
    payload = config._evaluation.payload
    if "benchmarks" in data:
        payload.setdefault("benchmarks", []).extend(data["benchmarks"])
    payload.update({key: value for key, value in data.items() if key != "benchmarks"})


def sample_cases(config, cases):
    """Apply smoke selection after filtering, preserving explicit case IDs."""
    if not config.getoption("case_id") and (
        config.getoption("quick") or config.getoption("first_parameter_only")
    ):
        return cases[:1]
    return cases


def emit_preflight(config, operator, ids):
    emit(config, {operator: {"result": "passed", "preflight_cases": ids}})


def benchmark_level(config):
    return config.getoption("level") or "comprehensive"


def emit_case_list(config, operator, rows):
    emit(config, {
        "schema_version": "flaggems.benchmark-case-list/v2",
        "benchmarks": [{
            "op_name": operator, "level": benchmark_level(config),
            "phase": "timing", "cases": rows,
        }],
    })


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    quick = config.getoption("quick")
    preflight = config.getoption("preflight_only")
    sample = quick or config.getoption("first_parameter_only")
    if sample or preflight:
        seen, keep, excluded = set(), [], []
        # A parametrized Imgproc entry point covers several distinct operators.
        operators_only = quick and any(_test_operator(item) for item in items)
        for item in items:
            benchmark = (_ROOT / "benchmark") in item.path.parents
            op = _test_operator(item)
            key = (benchmark, op, None if operators_only else item.nodeid.split("[")[0])
            if (
                (preflight and not benchmark)
                or (operators_only and not op)
                or (sample and key in seen)
            ):
                excluded.append(item)
            else:
                keep.append(item)
                seen.add(key)
        if preflight and not keep:
            raise pytest.UsageError("--preflight-only requires a benchmark test")
        config.hook.pytest_deselected(items=excluded)
        items[:] = keep
    if config.getoption("imgproc_suite"):
        conflicts = ("case_id", "profile_only", "dummy_candidate")
        if any(config.getoption(k) for k in conflicts):
            raise pytest.UsageError("Select the Imgproc suite or individual cases")
        operators = {operator_for(row) for row in core_cases()}
        names = {"test_installed_imgproc_benchmark"}
        if not config.getoption("list_cases"):
            names.add("test_installed_imgproc")
        keep = [
            item for item in items
            if getattr(item, "originalname", None) in names
            and _test_operator(item) in operators
        ]
        excluded = [item for item in items if item not in keep]
        config.hook.pytest_deselected(items=excluded)
        items[:] = keep
    marks = config.getoption("collect_marks")
    if marks:
        rows = [
            {"marks": [op], "nodeid": item.nodeid, "file": item.location[0]}
            for item in items
            if (op := _test_operator(item))
        ]
        write_json(marks, rows)
    dummy_operator = config.getoption("dummy_candidate")
    if dummy_operator:
        selected = [item for item in items if _test_operator(item) == dummy_operator]
    elif config.getoption("profile_only"):
        benchmark_dir = Path(__file__).resolve().parent / "benchmark"
        selected = [item for item in items if benchmark_dir in item.path.parents]
        if not selected:
            raise pytest.UsageError("--profile-only requires a benchmark test")
    elif config.getoption("case_id"):
        selected = list(items)
    else:
        return
    if config.getoption("case_id"):
        case_ids = set(config.getoption("case_id"))
        selected_cases = []
        found = set()
        canonical_ids = set()
        for item in selected:
            op = _test_operator(item)
            if (
                op is not None
                and getattr(item, "originalname", None)
                == "test_installed_imgproc_benchmark"
            ):
                matching = case_ids & {
                    row["case_id"]
                    for row in installed_benchmark_cases(op, timing=False)
                }
                if matching and config.getoption("profile_only"):
                    raise pytest.UsageError(
                        "Prepared Imgproc cases do not support --profile-only"
                    )
                if matching:
                    found.update(matching)
                    canonical_ids.update(matching)
                    selected_cases.append(item)
                continue
            if op is None or item.name != f"test_{op}_benchmark":
                continue
            matched = False
            for _, row in python_cases(op):
                matching = case_ids & {row["case_id"], row["legacy_case_id"]}
                if matching:
                    matched = True
                    found.update(matching)
                    canonical_ids.add(row["case_id"])
            if matched:
                selected_cases.append(item)
        if found != case_ids:
            raise pytest.UsageError(
                f"Unknown --case-id: {', '.join(sorted(case_ids - found))}"
            )
        config._flagcv_selected_cases = canonical_ids
        selected = selected_cases
    deselected = [item for item in items if item not in selected]
    if deselected:
        items[:] = selected
        config.hook.pytest_deselected(items=deselected)
