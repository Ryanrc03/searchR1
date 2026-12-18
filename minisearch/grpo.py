"""One synchronous clipped update per mixed group. No reference KL."""

import torch


def advantages(rewards):
    x = torch.tensor(rewards, dtype=torch.float32)
    return (x - x.mean()) / (x.std(unbiased=False) + 1e-8)


def surrogate(current, old, advantage, clip=0.2):
    ratio = (current - old).exp()
    return -torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage
    )


def token_logps(model, call):
    # Last prompt token predicts the first generated token.
    p, y = call["prompt_token_ids"], call["completion_token_ids"]
    if not p or not y or len(y) != len(call["loss_mask"]):
        raise ValueError("empty or misaligned call")
    ids = torch.tensor([p + y], device=next(model.parameters()).device)
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(y) + 1).logits
    lp = logits[0, :-1].float().log_softmax(-1)
    return lp.gather(1, ids[0, len(p) :, None]).flatten()


def terms(rows, adv=None):
    for i, row in enumerate(rows):
        n = sum(sum(c["loss_mask"]) for c in row["calls"])
        if n <= 0:
            raise ValueError("no action tokens")
        for call in row["calls"]:
            if any(call["loss_mask"]):
                yield call, 1 / (len(rows) * n), None if adv is None else float(adv[i])


def update(model, optimizer, rows, sft=False):
    if not sft:
        if len(rows) != 4 or len({r["task"]["task_id"] for r in rows}) != 1:
            raise ValueError("need four samples of one question")
        if any(not r["sample"] or r["mode"] != "h1" for r in rows):
            raise ValueError("expected on-policy H1 samples")
        adv = advantages([r["reward"] for r in rows])
        if not adv.any():
            return None
    else:
        adv = None
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    errors = []
    count = 0
    # Static scaling for FP16 base activations. LoRA parameters stay FP32.
    scale = 32
    for call, weight, a in terms(rows, adv):
        lp = token_logps(model, call)
        mask = torch.tensor(call["loss_mask"], dtype=torch.bool, device=lp.device)
        lp = lp[mask]
        count += lp.numel()
        if sft:
            loss = -lp.sum() * weight
        else:
            old = lp.new_tensor(call["old_logprobs"])[mask]
            errors.append((lp.detach() - old))
            loss = surrogate(lp, old, a).sum() * weight
        total += loss.detach().item()
        (loss * scale).backward()
    stats = dict(loss=total, action_tokens=count)
    if errors:
        diff = torch.cat(errors)
        if not torch.isfinite(diff).all() or diff.abs().max() >= 0.1:
            raise ValueError(f"behavior mismatch {diff.abs().max().item()}")
        ratio = diff.exp()
        stats.update(
            max_error=diff.abs().max().item(),
            ratio=ratio.mean().item(),
            clip_fraction=((ratio - 1).abs() > 0.2).float().mean().item(),
            advantages=adv.tolist(),
        )
    for p in trainable:
        p.grad.div_(scale)
    norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
    if norm.item() == 0:
        raise RuntimeError("zero gradient")
    before = [p.detach().clone() for p in trainable]
    optimizer.step()
    delta = (
        torch.stack(
            [(p.detach() - b).square().sum() for p, b in zip(trainable, before)]
        )
        .sum()
        .sqrt()
    )
    if not torch.isfinite(delta) or delta.item() == 0:
        raise RuntimeError("invalid adapter change")
    return dict(stats, grad_norm=norm.item(), delta=delta.item())
