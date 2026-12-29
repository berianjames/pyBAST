"""The results say where they come from, and the manuscript, where it is at hand, says what they say."""

import json

import paper
import pytest
import record

FROZEN = "stripe82/"  # the blind test, made before results were traced; see experiments/stripe82/README.md
RESULTS = sorted(p.relative_to(record.RESULTS).as_posix() for p in record.RESULTS.rglob("*.json"))


@pytest.mark.parametrize("name", [n for n in RESULTS if not n.startswith(FROZEN) or n.endswith("summary.json")])
def test_every_result_says_where_it_comes_from(name):
    made = json.loads((record.RESULTS / name).read_text())["made"]
    assert made["command"].split("python ")[1].startswith("experiments/") and made["commit"]
    assert made["clean"], "made with code that was not committed"


def test_every_source_in_the_index_exists():
    lines = [line.split("\t") for line in (record.RESULTS / "index.tsv").read_text().splitlines()[1:]]
    assert len(lines) > 200
    for macro, _, _, sources, command in lines:
        assert command
        for s in sources.split("; "):
            file, place = s.split(":/")
            d = json.loads((record.RESULTS / file).read_text())
            for key in place.split("/"):
                d = d[int(key)] if isinstance(d, list) else d[key]
            assert isinstance(d, (int, float)), macro


@pytest.mark.skipif(not (paper.PAPER / "ms.tex").exists(), reason="the manuscript is not here")
def test_the_manuscript_agrees_with_the_results():
    assert paper.check()


def test_a_number_without_a_source_is_refused():
    with pytest.raises(TypeError, match="cannot say which result"):
        paper.put("Invented", 1.23)
