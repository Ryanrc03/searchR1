import pytest

from minisearch.experiment import grade, play
from minisearch.policy import Scripted
from minisearch.runtime import PublicTask, Episode, Search


@pytest.mark.parametrize("answer,gold,expected", [
    ("The London!", "London", (1, 1.)),
    ("yes", "yes indeed", (0, 0.)),
    ("Red fox", "fox", (0, 2/3)),
    ("no", "yes", (0, 0.))])
def test_metrics(answer, gold, expected):
    ep = Episode(PublicTask("1", "Where?"), reason="answer", answer=answer)
    assert grade(ep, gold) == expected
    ep.reason = "invalid"
    assert grade(ep, gold) == (0, 0.)


@pytest.mark.parametrize("mode,expected", [
    ("direct", []), ("rag", [0]), ("oracle", [1]), ("h1", [2])])
def test_evidence_paths(mode, expected):
    docs = ["blue", "red", "yellow", "green"]
    actions = ["<search>yellow</search>"] if mode == "h1" else []
    ep = play(PublicTask("1", "blue"), Scripted(actions+["<answer>ok</answer>"]),
              Search(docs), docs, mode, [1])
    assert [h["id"] for e in ep.events for h in e.get("hits", [])] == expected


def test_no_rescue_of_missing_answer_tags():
    ep = play(PublicTask("1", "blue"), Scripted(["red"]), None, [], "direct")
    assert grade(ep, "red") == (0, 0.)
