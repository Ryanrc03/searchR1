"""Rebuild a fixture episode without generating. Optionally check logits."""
import argparse
import json
import math
from pathlib import Path

from .runtime import PublicTask, ModelCall, Search, run
from .fixtures import DOCS
from .policy import HF, MODEL, REV


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Replay:
    def __init__(self, row, tok=None, model=None):
        self.calls = iter(row["calls"])
        self.tok, self.model = tok, model
        self.max_error = 0.
        self.count = 0

    def generate(self, messages):
        call = ModelCall(**next(self.calls))
        if self.tok is None:
            return call
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True)
        check(ids == call.prompt_token_ids, "context mismatch")
        y = call.completion_token_ids
        check(self.tok.decode(y) == call.text, "completion mismatch")
        check(len(call.old_logprobs) == len(y) and call.loss_mask == [True]*len(y),
              "token alignment error")
        check(all(math.isfinite(v) and v <= 0 for v in call.old_logprobs), "bad logprob")
        self.count += len(y)
        if self.model is not None and y:
            import torch
            with torch.inference_mode():
                x = torch.tensor([ids+y], device="cuda")
                logits = self.model(x, use_cache=False).logits[0, len(ids)-1:-1].float()
                lp = logits.log_softmax(-1).gather(1, x[0, len(ids):, None]).flatten()
                diff = (lp - torch.tensor(call.old_logprobs, device="cuda")).abs()
                check(torch.isfinite(diff).all(), "nonfinite logprob")
                self.max_error = max(self.max_error, diff.max().item())
        return call


def inspect(row, tok=None, model=None):
    replay = Replay(row, tok, model)
    ep = run(PublicTask(**row["task"]), replay, Search(DOCS), row.get("prompt","original"))
    check(ep.events == row["events"] and len(ep.calls) == len(row["calls"]), "event mismatch")
    check((ep.reason, ep.answer) == (row["reason"], row["answer"]), "outcome mismatch")
    print(ep.task.task_id, ep.reason, "EM", row["reward"], "tokens", replay.count)
    for event in ep.events:
        print(" ", event["call_id"], event["action"], ascii(event["value"]),
              [h["id"] for h in event.get("hits", [])])
    return replay.max_error


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.path.read_text(encoding="utf8").splitlines()]
    tok = model = None
    if rows[0]["model"]:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
        if args.score:
            model = HF().model
            if rows[0].get("adapter"):
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, rows[0]["adapter"]).eval()
    err = max(inspect(row, tok, model) for row in rows)
    if model is not None:
        print("max absolute logprob error", err)
        check(err < 0.1, "FP16 smoke tolerance exceeded")
