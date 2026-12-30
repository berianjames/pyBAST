"""reproduce.sh asks only for scripts, steps and fields that exist. Nothing is run: another program stands in for Python and says what it was asked to do."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE / x) for x in ("decam", "gaia")]
PARTS = re.findall(r"^    (\w+)\)$", (HERE / "reproduce.sh").read_text(), re.M)


def asked(part, tmp_path):
    """[(FIELD or none, script, its arguments)] of one part."""
    spy = tmp_path / "python"
    spy.write_text('#!/bin/bash\necho "ASKED|$FIELD|$*"\n')
    spy.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("FIELD", "FOLD")} | dict(PYTHON=str(spy), SCHEDULE="schedule.db")
    r = subprocess.run(["bash", str(HERE / "reproduce.sh"), part], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stderr
    rows = [x.split("|", 2)[1:] for x in r.stdout.splitlines() if x.startswith("ASKED|")]
    return [(field, *what.split()) for field, what in rows]


def steps(script):
    """The steps that a script knows: the names in the tables of the code that runs when it is called. None if it has no such table."""
    main = [n for n in ast.parse((ROOT / script).read_text()).body if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test)]
    known = set()
    for n in (x for m in main for x in ast.walk(m)):
        if isinstance(n, ast.Dict):
            known |= {k.value for k in n.keys if isinstance(k, ast.Constant)}
        elif isinstance(n, ast.Call) and getattr(n.func, "id", "") == "dict":
            known |= {k.arg for k in n.keywords}
    if known:  # besides these, words that it looks for by themselves
        known |= {c.value for m in main for n in ast.walk(m) if isinstance(n, ast.Compare) for c in n.comparators if isinstance(c, ast.Constant)}
    return known or None


def test_all_parts_are_found():
    assert {"data", "sdss", "decam", "images", "simulations", "rubin", "paper"} <= set(PARTS)


@pytest.mark.parametrize("part", PARTS)
def test_every_command_asks_for_something_that_exists(part, tmp_path):
    import chromatic
    import fields

    commands = asked(part, tmp_path)
    assert commands
    for field, script, *args in commands:
        assert (ROOT / script).is_file(), script
        assert not field or field in fields._FIELDS, field
        known = steps(script)
        if known:
            assert set(args) <= known, (script, args)
        if script.endswith("gaia/chromatic.py"):  # one of the other deep fields or a part of a field; E1 is done with SDSS, without an argument
            assert set(args) <= {*fields.POINTINGS, *chromatic.PARTS, "published"}, args
        if script.endswith("zoom_fetch.py"):
            assert args[0] in {"E1", *fields.POINTINGS}, args
