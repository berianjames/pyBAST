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
