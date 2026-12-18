"""Rebuild H1 inputs, inspect fixed-action C2 and verify the resumed training prefix."""

import sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from .runtime import tools_episode, PublicTask, Search, replay_messages, initial_state
from .policy import Scripted
from .overnight import ROOT, read
from .train import new_policy, write
from .grpo import token_logps
from .study import BEST
from .hotpot import load
from .experiment import collect


@torch.no_grad()
def inspect_exclusions(out):
    """Compare incremental decoding and teacher forcing at the same checkpoint."""
    train, labels = load("train", ROOT / "data")
    details = []
    for mode in ("cost", "conditional"):
        d = out / mode
        for path in sorted(d.glob("group-*.json")):
            group = read(path)
            if not group.get("excluded"):
                continue
            step = group["version"]
            adapter = d / f"step-{step}" if step else BEST
            policy = new_policy(adapter, trainable=True)
            item = train[250 + group["index"]]
            worst = None
            for j, row in enumerate(group["rows"]):
                assert item["task_id"] == row["task"]["task_id"]
                for k, call in enumerate(row["calls"]):
                    lp = token_logps(policy.model, call)
                    old = lp.new_tensor(call["old_logprobs"])
                    diff = (lp - old).abs()
                    pos = int(diff.argmax())
                    if worst is None or diff[pos].item() > worst["error"]:
                        worst = dict(
                            mode=mode,
                            group=group["index"],
                            step=step,
                            sample=j,
                            call=k,
                            token=pos,
                            error=diff[pos].item(),
                            original=old[pos].item(),
                            forced=lp[pos].item(),
                        )
            original = group["rows"][worst["sample"]]
            replayed = collect(
                item, labels[item["task_id"]], "h1", policy, original["seed"], True
            )
            worst["identical_rollout"] = original["calls"] == replayed["calls"]
            details.append(worst)
            del policy
    write(out / "exclusions.json", details)


def divergence(a, b, key):
    for i, (x, y) in enumerate(zip(a, b)):
        if x[key] != y[key]:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))


def replay(out, policy):
    dev, _ = load("validation", ROOT / "data")
    rows = read(out / "h1.json")
    live = read(out / "c2.json")
    result = []
    for item, row, other in zip(dev, rows, live):
        task = PublicTask(**row["task"])
        assert item["task_id"] == task.task_id == other["task"]["task_id"]
        actions = [c["text"] for c in row["calls"]]
        ep = tools_episode(
            task,
            Scripted(actions),
            policy.tok,
            item["docs"],
            Search(item["docs"]),
            "c2",
        )
        assert len(ep.calls) == len(actions)
        messages = initial_state(task).messages
        lengths = []
        for i, c in enumerate(row["calls"]):
            before = policy.tok.apply_chat_template(
                messages, add_generation_prompt=True
            )
            assert before == c["prompt_token_ids"]
            after = policy.tok.apply_chat_template(
                replay_messages(task, "c2", ep.events[:i], ep.calls[:i]),
                add_generation_prompt=True,
            )
            lengths.append([len(before), len(after)])
            e = row["events"][i]
            if "hits" in e:
                assert e["hits"] == ep.events[i]["hits"]
                messages.extend(
                    [
                        dict(role="assistant", content=c["text"]),
                        dict(role="user", content=e["observation"]),
                    ]
                )
        result.append(
            dict(
                lengths=lengths,
                saved=sum(x - y for x, y in lengths),
                first_prompt=divergence(
                    row["calls"], other["calls"], "prompt_token_ids"
                ),
                first_action=divergence(row["calls"], other["calls"], "text"),
            )
        )
    assert len(result) == 30
    write(out / "replay.json", result)


@torch.no_grad()
def check_training(out):
    p = new_policy(BEST)
    replay(out, p)
    config = read(out / "config.json")
    reports = {}
    for mode in ("cost", "conditional"):
        d = out / mode
        pilot = torch.load(d / "pilot.pt", map_location="cpu", weights_only=True)
        assert pilot["next"] == 2 and pilot["seed"] == 50
        assert all(
            int(s["step"]) == pilot["steps"]
            for s in pilot["optimizer"]["state"].values()
        )
        reports[mode] = {}
        version = 0
        for i in range(3):
            g = read(d / f"group-{i:03d}.json")
            assert g["version"] == version
            if i == 2:
                assert g["version"] == pilot["steps"]
            adapter = BEST if not version else d / f"step-{version}"
            current = p if not version else new_policy(adapter)
            checks = []
            for j, row in enumerate(g["rows"]):
                assert (
                    row["seed"] == 42 + 4 * i + j
                    and row["task"]["task_id"] == config["train"][i]
                )
                for k, c in enumerate(row["calls"]):
                    assert (
                        len(c["completion_token_ids"])
                        == sum(c["loss_mask"])
                        == len(c["old_logprobs"])
                    )
                    lp = token_logps(current.model, c)
                    err = (lp - lp.new_tensor(c["old_logprobs"])).abs().max().item()
                    assert err < 0.1
                    checks.append(
                        dict(
                            sample=j,
                            call=k,
                            prompt=len(c["prompt_token_ids"]),
                            first_logit=len(c["prompt_token_ids"]) - 1,
                            action_tokens=len(lp),
                            old=c["old_logprobs"][0],
                            recomputed=lp[0].item(),
                            max_error=err,
                        )
                    )
            del current
            audit = dict(calls=checks)
            if i < 2 and g["stats"]:
                version += 1
                a, b = [
                    load_file(x / "adapter_model.safetensors")
                    for x in (adapter, d / f"step-{version}")
                ]
                delta = (
                    sum(
                        (a[key].float() - b[key].float()).square().sum().item()
                        for key in a
                    )
                    ** 0.5
                )
                assert abs(delta - g["stats"]["delta"]) < 1e-6
                audit["adapter_delta"] = delta
            reports[mode][i] = audit
    write(out / "verified.json", reports)


if __name__ == "__main__":
    check_training(Path(sys.argv[1]))
    inspect_exclusions(Path(sys.argv[1]))
