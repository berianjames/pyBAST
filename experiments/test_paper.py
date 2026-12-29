"""The results say where they come from, and the manuscripts, where they are at hand, say what they say."""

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
    assert len(lines) > 200 and {p for x in lines for p in x[3].split(", ")} == {name.removesuffix(".tex") for name in paper.PAPERS}
    for macro, _, _, _, sources, command in lines:
        assert command
        for s in sources.split("; "):
            file, place = s.split(":/")
            d = json.loads((record.RESULTS / file).read_text())
            for key in place.split("/"):
                d = d[int(key)] if isinstance(d, list) else d[key]
            assert isinstance(d, (int, float)), macro


@pytest.mark.skipif(not paper.manuscripts(), reason="the manuscripts are not here")
def test_the_manuscripts_agree_with_the_results():
    assert paper.check()


def test_a_typed_number_is_noticed(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "PAPER", tmp_path)
    page = "\\label{sec:data} %s \\begin{acknowledgments}"
    for text, seen in (("The error is 12.3~mas.", 1), ("The error is \\SomeRms~mas with 20 Gaia stars. It was 5~mas in \\citet{Someone}.", 0), ("We used 17 occasions and 4 nights.", 1), ("\\hbox{BP3M} is close to it, as in step (1).", 0), ("With \\hbox{DECam} it is 7~mas.", 1)):
        (tmp_path / "ms.tex").write_text(page % text)
        assert len(paper.typed("ms.tex")) == seen, text


def test_a_typed_number_is_noticed_in_an_appendix(tmp_path, monkeypatch):
    monkeypatch.setattr(paper, "PAPER", tmp_path)
    page = "\\label{sec:data} \\begin{acknowledgments} Grant 123. \\appendix \\label{sec:app_previous} %s \\label{sec:app_model} %s \\bibliography{refs}"
    for others, own, seen in (("They found 7.3~mas.", "The error is \\SomeRms~mas.", 0), ("", "The error is 12.3~mas.", 1)):  # an appendix on previous work may quote
        (tmp_path / "ms.tex").write_text(page % (others, own))
        assert len(paper.typed("ms.tex")) == seen, own


def test_a_number_without_a_source_is_refused():
    with pytest.raises(TypeError, match="cannot say which result"):
        paper.put("Invented", 1.23)
