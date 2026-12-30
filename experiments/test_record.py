import json

import numpy as np
import record


def test_numbers_remember_where_they_came_from(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "RESULTS", tmp_path)
    monkeypatch.setattr(record, "ROOT", tmp_path)
    (tmp_path / "in.txt").write_text("x")
    record.save("a/b", {"ours": {5: {"rms": np.float64(8.0)}}, "rival": {5: {"rms": 10}}, "list": np.arange(3), "name": "exp", "none": None}, inputs=[tmp_path / "in.txt"], settings=dict(reps=6))
    d = record.load("a/b")
    x = 100 * (1 - d["ours"]["5"]["rms"] / d["rival"]["5"]["rms"])
    assert np.isclose(x, 20) and set(x.src) == {"a/b.json:/ours/5/rms", "a/b.json:/rival/5/rms"}
    assert max(d["list"]).src == ("a/b.json:/list/2",) and (-abs(d["list"][1]) ** 2).src == ("a/b.json:/list/1",)
    assert f"{d['made']['settings']['reps']:.0f}" == "6" and d["made"]["settings"]["reps"].src == ("a/b.json:/made/settings/reps",)
    assert d["name"] == "exp" and d["none"] is None
    raw = json.loads((tmp_path / "a" / "b.json").read_text())
    assert raw["made"]["inputs"] == {"in.txt": record.sha256(tmp_path / "in.txt")} and raw["rival"]["5"]["rms"] == 10
    assert not hasattr(float(x), "src")


def test_changed_or_added_code_is_noticed(tmp_path, monkeypatch):
    import subprocess

    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True, text=True).stdout.strip()
    (tmp_path / "src").mkdir(), (tmp_path / "experiments" / "results").mkdir(parents=True)
    (tmp_path / "src" / "a.py").write_text("x = 1")
    git("init"), git("add", "."), git("commit", "-m", "first")
    first = git("rev-parse", "HEAD")
    monkeypatch.setattr(record, "ROOT", tmp_path)
    assert record._same(first)
    (tmp_path / "experiments" / "results" / "r.json").write_text("{}")
    assert record._same(first)  # results are not code
    (tmp_path / "src" / "b.py").write_text("y = 1")
    assert not record._same(first)
    git("add", "src"), git("commit", "-m", "second")
    assert not record._same(first) and record._same(git("rev-parse", "HEAD"))


def test_a_file_from_elsewhere_is_recorded_by_its_name(monkeypatch):
    monkeypatch.setattr(record.sys, "argv", ["experiments/rubin/schedule.py", "/somewhere/else/visits.db", "short", str(record.ROOT / "data" / "a.parquet")])
    assert record.made()["command"].split("python ")[1].split(" ")[1:] == ["visits.db", "short", str(record.ROOT / "data" / "a.parquet")]
