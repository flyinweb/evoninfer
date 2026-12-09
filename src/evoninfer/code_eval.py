"""Opt-in grading of three immutable Exercism tasks in a macOS sandbox."""

import ast
import json
import os
import re
import selectors
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from evoninfer.config import DATA

TASKS = {"transpose", "wordy", "bowling"}
DRIVER = """
import importlib, json, os, resource, sys, unittest
resource.setrlimit(resource.RLIMIT_CPU, (3,4))
resource.setrlimit(resource.RLIMIT_FSIZE, (0,0))
output=os.dup(1)
with open(os.devnull,'w') as devnull:
    os.dup2(devnull.fileno(),1)
    os.dup2(devnull.fileno(),2)
    sys.path.insert(0,os.getcwd())
    try:
        module=importlib.import_module(sys.argv[1]+'_test')
        suite=unittest.defaultTestLoader.loadTestsFromModule(module)
        result=unittest.TextTestRunner(stream=devnull).run(suite)
        errors=result.errors+result.failures
        summary=dict(ran=result.testsRun,failed=len(errors),skipped=len(result.skipped),
                     feedback=[str(t)+' '+s[-600:] for t,s in errors[:4]])
    except BaseException as exc:
        summary=dict(ran=0,failed=1,skipped=0,feedback=[type(exc).__name__+': '+str(exc)[:300]])
os.write(output,json.dumps(summary).encode()[:16000])
"""


@lru_cache(maxsize=1)
def runtime():
    """Resolve an isolated grading interpreter independently of the UI host."""
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        return None
    path, prefix = Path(sys.executable).resolve(), Path(sys.base_prefix)
    if getattr(sys, "frozen", False):
        try:
            python = subprocess.check_output(
                ["/usr/bin/xcrun", "-f", "python3"], text=True, timeout=3
            ).strip()
            path = Path(python).resolve()
            metadata = subprocess.check_output(
                [
                    str(path),
                    "-I",
                    "-S",
                    "-c",
                    "import sys; print(sys.base_prefix)",
                ],
                text=True,
                timeout=3,
            )
            prefix = Path(metadata.strip())
        except (OSError, subprocess.SubprocessError):
            return None
    prefix = prefix.resolve()
    # Framework launchers execute the app binary. Authorize and launch that
    # single executable directly under the existing grading profile.
    app = (prefix / "Resources/Python.app/Contents/MacOS/Python").resolve()
    if app.is_relative_to(prefix) and app.is_file():
        path = app
    return path, prefix


def _execute(command, work):
    """Cap both wall time and bytes returned by the grading child."""
    with subprocess.Popen(
        command,
        cwd=work,
        env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as child:
        try:
            result = bytearray()
            deadline = time.monotonic() + 6
            with selectors.DefaultSelector() as poll:
                poll.register(child.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ValueError("Grading time limit exceeded")
                    if not poll.select(min(0.1, remaining)):
                        # Darwin has no usable hard RLIMIT_DATA. Check the child from outside its sandbox.
                        sample = subprocess.run(
                            ["/bin/ps", "-o", "rss=", "-p", str(child.pid)],
                            capture_output=True,
                            text=True,
                            timeout=1,
                            check=False,
                        )
                        if (
                            sample.stdout.strip().isdigit()
                            and int(sample.stdout.strip()) > 384 * 1024
                        ):
                            raise ValueError("Grading memory limit exceeded")
                        continue
                    chunk = os.read(child.stdout.fileno(), 4096)
                    if not chunk:
                        break
                    result.extend(chunk)
                    if len(result) > 16384:
                        raise ValueError("Grader output exceeded its limit")
            if child.wait(timeout=max(0.01, deadline - time.monotonic())):
                raise ValueError("Grader exited unsuccessfully")
            return json.loads(result)
        finally:
            if child.poll() is None:
                child.kill()


def grade(task, source):
    """Execute one built-in suite in a read-only, network-denied child."""
    if (
        task not in TASKS
        or sys.platform != "darwin"
        or not Path("/usr/bin/sandbox-exec").is_file()
    ):
        raise ValueError(
            "Code grading requires a bundled task and macOS sandbox-exec"
        )
    tests = (DATA / "aider" / task / "tests.txt").read_text()
    count = sum(
        isinstance(n, ast.FunctionDef) and n.name.startswith("test_")
        for n in ast.walk(ast.parse(tests))
    )
    resolved = runtime()
    if not resolved:
        raise ValueError("No local code grading runtime is available")
    python, prefix = resolved
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory).resolve()
        (work / (task + ".py")).write_text(source)
        (work / (task + "_test.py")).write_text(tests)
        quote = json.dumps
        profile = (
            f'(version 1)(deny default)(import "system.sb")(allow sysctl-read)(allow file-read-metadata)'
            f"(allow process-exec (literal {quote(str(python))}))(allow file-read* (subpath {quote(str(prefix))}) (subpath {quote(str(work))}))"
            '(allow file-write-data (literal "/dev/null"))(deny network*)(deny process-fork)'
        )
        try:
            result = _execute(
                [
                    "/usr/bin/sandbox-exec",
                    "-p",
                    profile,
                    str(python),
                    "-I",
                    "-S",
                    "-B",
                    "-c",
                    DRIVER,
                    task,
                ],
                work,
            )
        except (ValueError, subprocess.SubprocessError) as exc:
            result = dict(
                ran=0,
                failed=1,
                skipped=0,
                feedback=[f"Test process failed ({type(exc).__name__})"],
            )
    return dict(
        result,
        total=count,
        passed=result["ran"] == count
        and not result["failed"]
        and not result["skipped"],
    )


def exercise(client, task):
    """Allow one repair using upstream test feedback and grade the final edit."""
    if task not in TASKS:
        raise ValueError("Unknown exercise")
    directory = DATA / "aider" / task
    messages = [
        dict(
            role="user",
            content=f"Implement {task}.py. Return the entire Python module in a single Python code block.\n"
            + (directory / "instructions.txt").read_text()
            + "\nStarter:\n"
            + (directory / "starter.txt").read_text(),
        )
    ]
    results = []
    fence = chr(96) * 3
    for _ in range(2):
        msg = client.turn(messages, cap=3072)
        text = msg.get("content") or ""
        found = re.search(
            fence + r"(?:python3?|py)?[ \t]*\n(.*?)\n?" + fence,
            text,
            re.S | re.I,
        )
        result = grade(task, found[1] if found else text)
        results.append({k: v for k, v in result.items() if k != "feedback"})
        if result["passed"]:
            break
        messages.extend(
            [
                msg,
                dict(
                    role="user",
                    content="Return the entire revised module.\n"
                    + "\n".join(result["feedback"]),
                ),
            ]
        )
    return dict(
        passed=result["passed"],
        detail=f"{max(0, result['ran'] - result['failed'])}/{result['total']} tests",
        attempts=results,
    )
