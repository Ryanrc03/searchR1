import json
import math
from types import SimpleNamespace

import pytest
import torch

from minisearch import train
from minisearch.runtime import ModelCall


def tasks(n):
    return [
        dict(task_id=str(i), question=f"Island {i}?", docs=["Island: Oslo", "X", "Y"])
        for i in range(n)
    ]


def test_split_before_filtering_rejects_duplicates():
    from minisearch.sft import split_tasks

    items = tasks(250)
    fit, valid = split_tasks(items, 42)
    assert (len(fit), len(valid)) == (200, 50)
    assert len({t["task_id"] for t in fit + valid}) == 250
    assert items == tasks(250)
    assert (fit, valid) == split_tasks(items, 42)
    assert valid != split_tasks(items, 43)[1]
    for extra in [dict(items[1], task_id="0"), dict(items[1], question=" ISLAND  0? ")]:
        with pytest.raises(ValueError):
            split_tasks(items + [extra], 42)


def test_validation_uses_mask_and_equal_episode_weight():
    model = Tiny()
    model.table.data[0, 1] = math.log(3)
    # Two equally weighted episodes, with one and two action tokens respectively.
    rows = [
        dict(
            calls=[
                dict(
                    prompt_token_ids=[0],
                    completion_token_ids=[1, 0],
                    loss_mask=[True, False],
                )
            ]
        ),
        dict(
            calls=[
                dict(
                    prompt_token_ids=[1],
                    completion_token_ids=[1, 1],
                    loss_mask=[True, True],
                )
            ]
        ),
    ]
    value = train.validation_loss(model, rows)
    assert value == pytest.approx((math.log(4 / 3) + math.log(2)) / 2)
    assert model.table.grad is None


def test_diverse_wrong_answers_do_not_imply_nonzero_rewards():
    from minisearch.sft import cold_metrics

    def group(q, answers, rewards):
        return [
            dict(
                task={"task_id": q},
                reason="answer" if a else "invalid",
                answer=a,
                reward=r,
            )
            for a, r in zip(answers, rewards)
        ]

    mixed = group("x", ["The Fox", "fox!", "bear", ""], [1, 1, 0, 0])
    wrong = group("y", ["cat", "dog", "cow", "owl"], [0] * 4)
    metrics = cold_metrics([mixed, wrong])
    assert metrics["nonzero_rate"] == 0.5
    assert metrics["distinct_answers"] == 3
    assert metrics["sample_em"] == 2 / 8
    for bad in [mixed[:3], mixed[:3] + wrong[:1]]:
        with pytest.raises(ValueError):
            cold_metrics([bad])


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.zeros(2, 2))

    def forward(self, input_ids, logits_to_keep, use_cache):
        return SimpleNamespace(logits=self.table[input_ids[:, -logits_to_keep:]])

    def save_pretrained(self, path, save_embedding_layers):
        from pathlib import Path

        Path(path).mkdir(exist_ok=True)
        torch.save(self.state_dict(), Path(path) / "weights.pt")


class Tokenizer:
    def encode(self, text, **kwargs):
        return [1]

    def decode(self, ids):
        return "Island: Oslo"

    def apply_chat_template(self, messages, **kwargs):
        return [0]


def labels_for(items):
    return {
        t["task_id"]: dict(
            answer="Oslo",
            facts={"title": ["Island"]},
            support=[0],
            support_end={"0": 12},
        )
        for t in items
    }


@pytest.fixture
def policy():
    return SimpleNamespace(
        model=Tiny(),
        tok=Tokenizer(),
        generate=lambda messages: ModelCall("<answer>Oslo</answer>", "action"),
    )


def test_sft_only_restores_best_files_and_stops_on_ties(tmp_path, monkeypatch, policy):
    from minisearch import sft

    items = tasks(15)
    labels = labels_for(items)
    # Hold loss fixed after the second epoch while actual optimizer steps continue.
    losses = iter([1.2, 0.9, 0.9, 1.1])
    monkeypatch.setattr(sft, "validation_loss", lambda model, rows: next(losses))
    out = tmp_path / "study"
    sft.warm_start(policy, items, labels, out)
    rows = json.loads((out / "metrics.json").read_text())
    assert [r["epoch"] for r in rows] == [1, 2, 3, 4]
    assert rows[0]["steps"] == 2
    assert rows[0]["em"] == rows[0]["f1"] == rows[0]["valid_rate"] == 1
    assert rows[0]["coverage"] == rows[0]["searches"] == 0
    assert rows[0]["grad_norm"] > 0 and rows[0]["delta"] > 0
    assert rows[0]["train_loss"] > rows[-1]["train_loss"]
    assert (out / "best/weights.pt").read_bytes() == (
        out / "epoch-02/weights.pt"
    ).read_bytes()
    assert (out / "best/weights.pt").read_bytes() != (
        out / "epoch-04/weights.pt"
    ).read_bytes()
    assert "epoch-02" in (out / "report.md").read_text(encoding="utf8")
    assert (out / "curves.png").read_bytes().startswith(b"\x89PNG")
    groups = json.loads((out / "epoch-01/samples.json").read_text())
    assert len(groups) == 3
    assert [[r["seed"] for r in g] for g in groups] == [
        list(range(i, i + 4)) for i in (42, 46, 50)
    ]
    with pytest.raises(FileExistsError):
        sft.warm_start(policy, items, labels, out)


def test_cli_uses_only_train_files_and_limits_epochs(tmp_path, monkeypatch, policy):
    from minisearch import sft

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sft, "new_policy", lambda: policy)
    data = sft.ROOT / "data"
    data.mkdir(parents=True)
    items = tasks(251)
    labels = labels_for(items)
    manifest = dict(revision=sft.REVISION, train=list(labels), validation=["dev"])
    # No development examples or labels are available to the runner.
    train.write(data / "train.public.json", items)
    train.write(data / "train.private.json", labels)
    train.write(data / "manifest.json", manifest)
    out = tmp_path / "study"
    sft.main(["--out", str(out), "--epochs", "1"])
    split = json.loads((out / "manifest.json").read_text())
    assert set(split["train_ids"] + split["validation_ids"]) == set(list(labels)[:250])
    assert len(json.loads((out / "metrics.json").read_text())) == 1
    assert not (out / "epoch-02").exists()
    train.write(data / "manifest.json", dict(manifest, validation=["1"]))
    with pytest.raises(ValueError, match="overlapping"):
        sft.main(["--out", "bad"])


def test_protect_overnight_and_reject_invalid_options():
    from minisearch import sft

    with pytest.raises(ValueError):
        sft.warm_start(None, [], {}, sft.ROOT / "new-run")
    for arg in ("--epochs", "--patience"):
        with pytest.raises(SystemExit):
            sft.main([arg, "0"])
