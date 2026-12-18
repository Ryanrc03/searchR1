from .runtime import ModelCall

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REV = "7ae557604adf67be50417f59c2c2f167def9a775"


class Scripted:
    def __init__(self, actions):
        self.actions = iter(actions)

    def generate(self, messages):
        return ModelCall(next(self.actions), "script")


class HF:
    def __init__(self, sample=False, model_id=MODEL, revision=REV):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.sample = sample
        torch.manual_seed(42)
        self.tok = AutoTokenizer.from_pretrained(
            model_id, revision=revision, local_files_only=True
        )
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=revision,
                local_files_only=True,
                torch_dtype=torch.float32 if "1.5B" in model_id else torch.float16,
                attn_implementation="eager",
            )
            .cuda()
            .eval()
        )

    def generate(self, messages):
        return self.generate_limited(messages, 128, False)

    def generate_limited(self, messages, limit, allow_read):
        import torch
        from transformers import (
            GenerationConfig,
            StoppingCriteria,
            StoppingCriteriaList,
        )

        tok = self.tok
        ids = tok.apply_chat_template(messages, add_generation_prompt=True)
        n = len(ids)
        if n + limit > 2048:
            return ModelCall("", "overflow", ids)

        class EndAction(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                tail = tok.decode(input_ids[0, n:].tolist())
                return (
                    "</search>" in tail
                    or "</answer>" in tail
                    or (allow_read and "</read>" in tail)
                )

        config = GenerationConfig(
            max_new_tokens=limit,
            do_sample=self.sample,
            top_k=0 if self.sample else 50,
            top_p=1.0,
            temperature=1.0,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=tok.pad_token_id,
            return_dict_in_generate=True,
            output_logits=True,
        )
        x = torch.tensor([ids], device="cuda")
        with torch.inference_mode():
            out = self.model.generate(
                x,
                attention_mask=torch.ones_like(x),
                generation_config=config,
                stopping_criteria=StoppingCriteriaList([EndAction()]),
            )
            tokens = out.sequences[0, n:]
            logits = torch.cat(out.logits).float()
            lp = logits.log_softmax(-1).gather(1, tokens[:, None]).flatten().tolist()
        text = tok.decode(tokens.tolist())
        stops = (
            ("</answer>", "</search>", "</read>")
            if allow_read
            else ("</answer>", "</search>")
        )
        reason = (
            "action"
            if any(s in text for s in stops)
            else ("length" if len(tokens) == limit else "eos")
        )
        return ModelCall(text, reason, ids, tokens.tolist(), lp, [True] * len(tokens))
