"""Run one submission per disposable local container, or report static scores only."""

import ast
import json
import subprocess
import warnings

# Only this fixed program runs in the container. Submission and fixtures arrive over stdin.
WORKER = """
import json,sys,signal
signal.alarm(4)
source,name,tests=json.load(sys.stdin)
allowed={key:__builtins__.__dict__[key] for key in (
    'abs all any bool dict enumerate filter float int len list map max min next iter pow '
    'range reversed round set sorted str sum tuple zip isinstance ord chr divmod').split()}
env={'__builtins__':allowed}
passed=errors=0
try:
    exec(compile(source,'submission','exec'),env)
except BaseException:
    errors=len(tests)
else:
    for arg,want in tests:
        try:
            got=env[name](arg)
            passed+=int(type(got) is type(want) and got==want)
        except BaseException:
            errors+=1
print(json.dumps([passed,errors]))
"""


def grade(item, completion, stopped, image=None):
    source = item["prompt"] + completion
    result = {"parse": 0}
    if image:
        result.update(pass_at_1=0, test_fraction=0.0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
            compile(tree, "submission", "exec")
    except (SyntaxError, ValueError, RecursionError):
        return dict(result, status="syntax")
    result["parse"] = 1
    if not stopped:
        return dict(result, status="truncated")
    if not image:
        return dict(result, status="unavailable")
    if (
        len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
        or any(
            isinstance(node, (ast.Import, ast.ImportFrom))
            or isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            for node in ast.walk(tree)
        )
    ):
        return dict(result, status="unsupported")
    # Force the local Unix socket even if the user has a remote default Docker context.
    cmd = [
        "docker",
        "--host",
        "unix:///var/run/docker.sock",
        "run",
        "--rm",
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--cpus=1",
        "--memory=128m",
        "--memory-swap=128m",
        "--pids-limit=8",
        "--ulimit",
        "cpu=1:2",
        "--ulimit",
        "fsize=0:0",
        "--log-driver=none",
        "-i",
        "--entrypoint=python",
        image,
        "-ISB",
        "-c",
        WORKER,
    ]
    tests = item["tests"]
    try:
        done = subprocess.run(
            cmd,
            input=json.dumps([source, item["name"], tests]),
            text=True,
            capture_output=True,
            timeout=8,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return dict(result, status="timeout")
    except FileNotFoundError:
        return {"parse": 1, "status": "unavailable"}
    if done.returncode in (125, 126, 127):
        return {"parse": 1, "status": "unavailable"}
    if done.returncode:
        return dict(result, status="timeout" if done.returncode in (142, 152, 137) else "exception")
    passed, errors = json.loads(done.stdout)
    return dict(
        result,
        status="exception" if errors else "pass" if passed == len(tests) else "failed",
        test_fraction=passed / len(tests),
        pass_at_1=int(passed == len(tests)),
    )


def checked_image(image):
    """Do not publish a zero pass rate when no valid submission reaches a working sandbox."""
    if image:
        probe = {"prompt": "def identity(x):\n    return", "name": "identity", "tests": [[7, 7]]}
        if grade(probe, " x", True, image)["status"] == "pass":
            return image
        print("Python sandbox unavailable. Reporting static scores only.", flush=True)
    return None
