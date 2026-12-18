from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Protocol

from rank_bm25 import BM25Okapi


@dataclass(frozen=True)
class PublicTask:
    task_id: str
    question: str
    corpus_ref: str = "tiny-v1"


@dataclass(frozen=True)
class Action:
    kind: str
    value: str = ""


@dataclass
class ModelCall:
    text: str
    stop_reason: str
    prompt_token_ids: list[int] = field(default_factory=list)
    completion_token_ids: list[int] = field(default_factory=list)
    old_logprobs: list[float] = field(default_factory=list)
    loss_mask: list[bool] = field(default_factory=list)


class Policy(Protocol):
    def generate(self, messages: list[dict]) -> ModelCall: ...


@dataclass
class AgentState:
    messages: list[dict]
    queries: list[str] = field(default_factory=list)


@dataclass
class Episode:
    task: PublicTask
    calls: list[ModelCall] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    reason: str = "turn_limit"
    answer: str = ""


def parse(text: str) -> Action:
    match = re.fullmatch(
        r"\s*(?:<think>[^<>]*</think>\s*)?<(search|answer)>([^<>]+)</\1>\s*", text, re.S
    )
    if not match or not match[2].strip():
        return Action("invalid")
    return Action(match[1], match[2].strip())


def words(text):
    return re.findall(r"\w+", text.lower())


class Search:
    def __init__(self, docs):
        self.docs = docs
        self.index = BM25Okapi([words(d) for d in docs])

    def __call__(self, query, k=2):
        scores = self.index.get_scores(words(query))
        ids = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [
            dict(id=i, rank=r, text=self.docs[i])
            for r, i in enumerate(ids[:k], 1)
            if scores[i] > 0
        ]


SYSTEM = """Use the local library to answer the question. Output ONE action only.
To look up a name or title, output <search>keywords</search> and wait.
After reading the results, search again if needed or output <answer>short answer</answer>.
No explanations. You have at most 3 searches."""


def initial_state(task, prompt="guided"):
    question = task.question
    state = AgentState([dict(role="system", content=SYSTEM)])
    if prompt == "guided":
        for role, content in [
            ("user", "Where was the author of Frost Road born?"),
            ("assistant", "<search>Frost Road</search>"),
            (
                "user",
                "<information>Frost Road was written by Lina Stone.</information>",
            ),
            ("assistant", "<search>Lina Stone</search>"),
            ("user", "<information>Lina Stone was born in Leeds.</information>"),
            ("assistant", "<answer>Leeds</answer>"),
            ("user", "Who wrote Winter Sun?"),
            ("assistant", "<search>Winter Sun</search>"),
            ("user", "<information>Winter Sun was written by Tim Fox.</information>"),
            ("assistant", "<answer>Tim Fox</answer>"),
        ]:
            state.messages.append(dict(role=role, content=content))
    state.messages.append(dict(role="user", content=question))
    return state


def run(task: PublicTask, policy: Policy, search: Search, prompt="guided") -> Episode:
    ep = Episode(task)
    state = initial_state(task, prompt)
    for turn in range(4):
        try:
            call = policy.generate(state.messages)
        except TimeoutError:
            ep.reason = "infra_timeout"
            break
        ep.calls.append(call)
        action = parse(call.text)
        event = dict(call_id=turn, action=action.kind, value=action.value)
        ep.events.append(event)
        if call.stop_reason in ("overflow", "length"):
            ep.reason = call.stop_reason
            break
        if action.kind == "answer":
            ep.reason, ep.answer = "answer", action.value
            break
        if action.kind == "invalid":
            ep.reason = "invalid"
            break
        if len(state.queries) >= 3:
            ep.reason = "search_limit"
            break
        state.queries.append(action.value)
        hits = search(action.value)
        body = "\n".join(f"[{h['id']}] {html.escape(h['text'])}" for h in hits)
        obs = f"<information>\n{body or 'No results'}\n</information>"
        if len(state.queries) == 3:
            obs += "\nNo searches left. Output <answer>short answer</answer>."
        event.update(hits=hits, observation=obs)
        state.messages.extend(
            [dict(role="assistant", content=call.text), dict(role="user", content=obs)]
        )
    return ep


READ_SYSTEM = """Use the local library. Output ONE action only.
<search>keywords</search> returns document IDs and short previews.
<read>id</read> reads one document from those results.
<answer>short answer</answer> ends the task. No explanations.
You may search 3 times and read {read_limit} times."""


def tool_messages(task, mode, read_limit=3):
    if mode == "c2":
        return initial_state(task).messages
    if mode not in ("h2", "h3"):
        raise ValueError(mode)
    examples = [
        "Where was the author of Frost Road born?",
        "<search>Frost Road</search>",
        "<information>[0] Frost Road</information>",
        "<read>0</read>",
        "<information>[0] Frost Road was written by Lina Stone.</information>",
        "<search>Lina Stone</search>",
        "<information>[1] Lina Stone</information>",
        "<read>1</read>",
        "<information>[1] Lina Stone was born in Leeds.</information>",
        "<answer>Leeds</answer>",
        "Who wrote Winter Sun?",
        "<search>Winter Sun</search>",
        "<information>[2] Winter Sun</information>",
        "<read>2</read>",
        "<information>[2] Winter Sun was written by Tim Fox.</information>",
        "<answer>Tim Fox</answer>",
        task.question,
    ]
    return [dict(role="system", content=READ_SYSTEM.format(read_limit=read_limit))] + [
        dict(role="assistant" if i % 2 else "user", content=s)
        for i, s in enumerate(examples)
    ]


def replay_messages(task, mode, events, calls, read_limit=3):
    messages = tool_messages(task, mode, read_limit)
    for event, call in zip(events, calls):
        messages.extend(
            [
                dict(role="assistant", content=call.text),
                dict(role="user", content=event["observation"]),
            ]
        )
    return messages


def tools_episode(task, policy, tok, docs, search, mode, *, read_limit=3):
    """C2 keeps the first text for each hit. H3 indexes first reads by event."""
    ep = Episode(task)
    split = mode != "c2"
    reads = read_limit if split else 0
    queries = []
    seen = set()
    memory = {}
    tool_left, gen_left = 960, 512
    for turn in range(4 + reads):
        messages = replay_messages(task, mode, ep.events, ep.calls, read_limit)
        if gen_left <= 0:
            ep.reason = "generation_limit"
            break
        try:
            if hasattr(policy, "generate_limited"):
                call = policy.generate_limited(messages, min(128, gen_left), split)
            else:
                call = policy.generate(messages)
        except TimeoutError:
            ep.reason = "infra_timeout"
            break
        ep.calls.append(call)
        gen_left -= len(call.completion_token_ids)
        action = parse(call.text)
        match = re.fullmatch(r"\s*<read>([0-9]{1,9})</read>\s*", call.text)
        if split and match:
            action = Action("read", str(int(match[1])))
        event = dict(call_id=turn, action=action.kind, value=action.value)
        ep.events.append(event)
        if call.stop_reason in ("overflow", "length"):
            ep.reason = call.stop_reason
            break
        if action.kind == "answer":
            ep.reason, ep.answer = "answer", action.value
            break
        if action.kind == "invalid":
            ep.reason = "invalid"
            break
        if action.kind == "search":
            if len(queries) >= 3:
                ep.reason = "search_limit"
                break
            queries.append(action.value)
            results = search(action.value)
        else:
            j = int(action.value)
            if j not in seen:
                ep.reason = "unseen_id"
                break
            if reads == 0:
                ep.reason = "read_limit"
                break
            reads -= 1
            results = [dict(id=j, rank=1)]
        hits = []
        lines = []
        for h in results:
            j = h["id"]
            limit = 32 if split and action.kind == "search" else 160
            tokens = tok.encode(docs[j], add_special_tokens=False)[
                : min(limit, tool_left)
            ]
            text = tok.decode(tokens)
            tool_left -= len(tokens)
            hits.append(dict(id=j, rank=h["rank"], text=text))
            if not split and j in seen:
                lines.append(f"[{j}] (already shown)")
            else:
                lines.append(f"[{j}] {html.escape(text)}")
            seen.add(j)
        if action.kind == "read":
            memory.setdefault(action.value, turn)
        event.update(hits=hits, tool_left=tool_left)
        body = "\n".join(lines) or "No results"
        obs = f"<information>\n{body}\n</information>"
        if mode == "h3":
            event["memory"] = memory.copy()
            obs += f"\nQueries: {html.escape(str(queries))}. Evidence:"
            for key, src in memory.items():
                obs += f"\n[{key}] turn {src}: " + html.escape(
                    ep.events[src]["hits"][0]["text"]
                )
        if split:
            obs += f"\nBudget remaining: {3 - len(queries)} searches, {reads} reads."
        if len(queries) == 3 and reads == 0:
            obs += "\nNo searches left. Output <answer>short answer</answer>."
        event["observation"] = obs
    return ep
