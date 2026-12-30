"""Where a result came from, and where a number in the paper came from.

Every experiment stores what it found with ``save``, in experiments/results/<name>.json, together with the command, the commit, its settings
and the checksums of what it read. ``load`` returns the same numbers, each of which remembers its file and place, also after arithmetic.
experiments/paper.py turns them into the macros of the manuscript and refuses a number that cannot say where it came from.
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
from multiprocessing import parent_process
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _git(*args):
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def _same(commit):
    """Is the code on disk that of this commit, with nothing changed or added?"""
    code = "--", "src", "experiments", ":!experiments/results"
    return not (_git("diff", "--name-only", commit, *code) or _git("ls-files", "--others", "--exclude-standard", *code))


# as it was when the program started and its code was read; worker processes save nothing and need not look
COMMIT = _git("rev-parse", "--short=12", "HEAD") if parent_process() is None else ""
CLEAN = bool(COMMIT) and _same(COMMIT)


def _named(argument):
    """A file from elsewhere by its name alone: where it lay on one computer is of no use to others."""
    return Path(argument).name if argument.startswith("/") and not Path(argument).resolve().is_relative_to(ROOT) else argument


def made(inputs=(), settings=None):
    """Command, commit, versions, settings and checksums. ``clean`` says whether the code that ran is the code of that commit, from the start of the
    program to now."""
    import numpy
    import scipy

    script = Path(sys.argv[0]).resolve()
    command = " ".join([str(script.relative_to(ROOT)) if script.is_relative_to(ROOT) else script.name, *map(_named, sys.argv[1:])])
    env = " ".join(f"{k}={os.environ[k]}" for k in ("FOLD", "FIELD") if k in os.environ)
    return dict(command=f"{env} python {command}".strip(), commit=COMMIT, clean=CLEAN and _same(COMMIT),
                versions=dict(python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__),
                settings=dict(settings or {}), inputs={str(Path(p).resolve().relative_to(ROOT)): sha256(p) for p in inputs})


def plain(x):
    """Numbers and arrays of any library as JSON has them."""
    if isinstance(x, dict):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)) or type(x).__name__ == "ndarray":
        return [plain(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    return x if x is None or isinstance(x, (str, bool, int)) else float(x)


def save(name, result, inputs=(), settings=None):
    """Write experiments/results/<name>.json."""
    p = RESULTS / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(made=made(inputs, settings), **plain(result)), indent=1) + "\n")
    print(f"saved {p.relative_to(ROOT)}")


class Value(float):
    """A number that remembers which results it was computed from."""

    __slots__ = ("src",)

    def __new__(cls, v, src=()):
        x = super().__new__(cls, v)
        x.src = tuple(dict.fromkeys(src))
        return x


def _traced(op):
    f = getattr(float, op)

    def g(self, *other):
        r = f(self, *map(float, other))
        return r if r is NotImplemented else Value(r, self.src + tuple(s for o in other for s in getattr(o, "src", ())))

    return g


for _op in ("add", "radd", "sub", "rsub", "mul", "rmul", "truediv", "rtruediv", "pow", "rpow", "neg", "abs"):
    setattr(Value, f"__{_op}__", _traced(f"__{_op}__"))


def _wrap(x, src):
    if isinstance(x, dict):
        return {k: _wrap(v, f"{src}/{k}") for k, v in x.items()}
    if isinstance(x, list):
        return [_wrap(v, f"{src}/{i}") for i, v in enumerate(x)]
    return Value(x, (src,)) if isinstance(x, (int, float)) and not isinstance(x, bool) else x


def load(name):
    """The result file experiments/results/<name>.json, with every number traced as '<name>.json:/key/key'."""
    return _wrap(json.loads((RESULTS / f"{name}.json").read_text()), f"{name}.json:")
