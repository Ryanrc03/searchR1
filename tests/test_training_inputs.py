import pytest
from minisearch.grpo import update
from minisearch.train import demonstrate


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, **kwargs):
        return self.encode(messages[-1]["content"])


def test_sft_requires_retrieval_and_visible_support():
    docs = ["Island: Written by Ada", "Ada: Born in Oslo", "Paris", "Rome", "London"]
    item = dict(task_id="x", question="Author of Island born where?", docs=docs)
    label = dict(
        answer="Oslo",
        facts={"title": ["Island", "Ada"]},
        support=[0, 1],
        support_end={"0": len(docs[0]), "1": len(docs[1])},
    )
    ep = demonstrate(item, label, Tokenizer())
    assert ep["answer"] == "Oslo"
    assert ep["calls"][0]["text"] == "<search>Island</search>"
    assert "Oslo" not in Tokenizer().decode(ep["calls"][0]["prompt_token_ids"])
    assert all(
        len(c["loss_mask"]) == len(c["completion_token_ids"]) for c in ep["calls"]
    )
    docs[1] = "Ada: " + " " * 200 + "Born in Oslo"
    label["support_end"]["1"] = len(docs[1])
    assert demonstrate(item, label, Tokenizer()) is None


def test_reject_mixed_tasks_or_decoding():
    row = dict(task={"task_id": "x"}, mode="h1", sample=True, reward=0)
    with pytest.raises(ValueError):
        update(None, None, [row] * 3 + [dict(row, task={"task_id": "y"})])
    with pytest.raises(ValueError):
        update(None, None, [row] * 3 + [dict(row, sample=False)])
