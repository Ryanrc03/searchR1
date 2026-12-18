from dataclasses import dataclass
import re
import string

from .runtime import PublicTask

DOCS = [
    "The novel Silver Lantern was written by Mira Venn.",
    "Mira Venn was born in Larkport.",
    "The novel Copper Garden was written by Felix Orro.",
    "Felix Orro was born in Bellford.",
    "The tallest tower in Brinbay is the Azure Spire.",
    "The museum in Bellford opened in 1987.",
    "The museum in Larkport opened in 1962.",
    "The capital of Norvia is Westvale.",
    "The river flowing through Westvale is the Orin.",
    "The Northwind train stops in Brinbay."
]

TASKS = [
    PublicTask("fixture_2hop", "In which city was the author of Silver Lantern born?"),
    PublicTask("author", "Who wrote the novel Copper Garden?"),
    PublicTask("tower", "What is the name of the tallest tower in Brinbay?"),
    PublicTask("museum", "In what year did the museum in Bellford open?"),
    PublicTask("river", "Which river flows through the capital of Norvia?"),
    PublicTask("unknown", "Who composed the opera Glass Harbor?")
]


@dataclass(frozen=True)
class Labels:
    answer: str
    support: tuple


LABELS = dict(zip([t.task_id for t in TASKS], [
    Labels("Larkport", (0, 1)), Labels("Felix Orro", (2,)),
    Labels("Azure Spire", (4,)), Labels("1987", (5,)),
    Labels("Orin", (7, 8)), Labels("unknown", ())
]))

SCRIPTS = [
    ["Silver Lantern", "Mira Venn", "=Larkport"],
    ["Copper Garden", "=Felix Orro"], ["Brinbay tower", "=Azure Spire"],
    ["Bellford museum", "=1987"], ["Norvia", "Westvale", "=Orin"],
    ["Glass Harbor", "=unknown"]
]


def script(i):
    for item in SCRIPTS[i]:
        if item.startswith("="):
            yield f"<answer>{item[1:]}</answer>"
        else:
            yield f"<search>{item}</search>"


def normalize(s):
    clean = s.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", clean).split())


def score(ep, labels):
    if ep.reason.startswith("infra"):
        return None
    return int(ep.reason == "answer" and normalize(ep.answer) == normalize(labels.answer))
