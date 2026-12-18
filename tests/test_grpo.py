import pytest
import torch
from types import SimpleNamespace
from minisearch.grpo import advantages, surrogate, terms, token_logps, update


@pytest.mark.parametrize("r", [0, 1])
def test_uniform(r):
    rows = [dict(task={"task_id": "x"}, mode="h1", sample=True, reward=r)] * 4
    assert update(None, None, rows) is None


def test_clip_and_sign():
    a = advantages([1, 0, 0, 0])
    assert a.tolist() == pytest.approx([3**0.5] + [-1 / 3**0.5] * 3)
    x = torch.tensor([1.0, 1.0, 1.5, 0.5]).log().requires_grad_()
    loss = surrogate(x, torch.zeros(4), torch.tensor([1.0, -1.0, 1.0, -1.0]))
    assert loss.tolist() == pytest.approx([-1, 1, -1.2, 0.8])
    loss.sum().backward()
    assert x.grad.tolist() == pytest.approx([-1, 1, 0, 0])


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.arange(25.0).reshape(5, 5) / 10)

    def forward(self, input_ids, logits_to_keep, use_cache):
        return SimpleNamespace(logits=self.table[input_ids[:, -logits_to_keep:]])


def call(p, y, mask):
    return dict(prompt_token_ids=p, completion_token_ids=y, loss_mask=mask)


def test_mask_shift_prefix_and_episode_weight():
    m = Tiny()
    a = call([0, 1], [2], [True])
    b = call([0, 1, 2, 3], [4, 0], [True, False])
    c = call([4], [3], [True])
    rows = [dict(calls=[a, b]), dict(calls=[c])]
    weights = list(terms(rows))
    assert [w for _, w, _ in weights] == [0.25, 0.25, 0.5]
    joined = token_logps(m, call([0, 1], [2, 3, 4], [True, False, True]))
    assert torch.allclose(
        joined[[0, 2]], torch.cat([token_logps(m, a), token_logps(m, b)[:1]])
    )
    loss = sum(-token_logps(m, t)[t["loss_mask"]].sum() * w for t, w, _ in weights)
    loss.backward()
    assert m.table.grad[0].abs().sum() == m.table.grad[2].abs().sum() == 0
    assert m.table.grad[1, 2] < 0 and m.table.grad[3, 4] < 0


def test_update_and_nonprefix():
    model = Tiny()
    rows = []
    for i in range(4):
        calls = [call([0, 1], [i], [True]), call([3, 2], [i], [True])]
        for t in calls:
            t["old_logprobs"] = token_logps(model, t).tolist()
        rows.append(
            dict(
                task=dict(task_id="q"),
                sample=True,
                mode="h1",
                calls=calls,
                reward=int(i == 0),
            )
        )
    res = update(model, torch.optim.AdamW(model.parameters()), rows)
    assert res["delta"] > 0 and res["ratio"] == 1 and res["clip_fraction"] == 0
