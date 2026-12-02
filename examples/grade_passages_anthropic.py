"""A grade command for the search tools: question + passages on stdin -> one grade per passage on stdout.

Point the server at it (no shell is involved; use the Python that has `anthropic` installed):

    VAULT_SEARCH_GRADE_CMD="/path/to/python /path/to/examples/grade_passages_anthropic.py"

The server then sends each `broad_search` list through it before answering and drops the passages
graded below VAULT_SEARCH_GRADE_KEEP (default 2), so the model that called the tool reads fewer,
more relevant passages. It reads the key from the environment variable ANTHROPIC_API_KEY and the
model from VAULT_SEARCH_GRADE_MODEL (default: a small, cheap model).

Contract (any other command that follows it works as well, e.g. a local model):
  stdin  = JSON {"question": "...", "passages": [{"id": "1", "text": "..."}, ...]}
  stdout = JSON [{"id": "1", "g": 0-3}, ...]   (missing ids are kept by the server, ungraded)
  exit 0

Grades: 3 answers part of the question, 2 discusses what it asks about (an answer would cite it),
1 mentions the topic in passing or answers a neighbouring question, 0 unrelated.

A 100-passage list is about 40k input tokens. The question and the passage excerpts leave your
machine: keep folders with patient data out of it (VAULT_SEARCH_GRADE_SKIP).
"""
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

MODEL_DEFAULT = "claude-haiku-5-5"
BATCH = 25
SYSTEM = "You grade retrieved passages for a clinician's question. Output JSON only."
PROMPT = """Question from a physician:
{q}

Below are passages a search found in the physician's library (textbooks, clinical guidelines, lecture notes,
the physician's own notes). Grade each one by whether the physician would want to read it when answering THIS
question:
3 = directly answers part of the question (a criterion, cause, condition, finding, value, risk, recommendation or
    management step it asks about)
2 = directly discusses what the question asks about, so an answer would draw on it or cite it
1 = mentions the topic only in passing, or is about a related but different question
0 = unrelated (including reference lists, indexes and tables of contents)
Judge the content, not the source or the language. A passage may be cut off; grade what is shown.
Reply with a JSON array covering every passage: [{{"id": <number>, "g": <0-3>}}, ...]

{blocks}"""


def build_prompt(question: str, texts: list[str]) -> str:
    blocks = "\n\n".join(f"[{i + 1}] {t}" for i, t in enumerate(texts))
    return PROMPT.format(q=question.strip(), blocks=blocks)


def parse(text: str, n: int) -> list:
    """Grades for passages 1..n from the model's reply (None where it gave none)."""
    m = re.search(r"\[.*\]", text, re.S)
    got = {}
    if m:
        try:
            for x in json.loads(m.group(0)):
                g = int(x["g"])
                if 0 <= g <= 3:
                    got[int(x["id"])] = g
        except (ValueError, KeyError, TypeError):
            got = {}
    return [got.get(i + 1) for i in range(n)]


def grade_batch(client, model: str, question: str, texts: list[str]) -> tuple[list, object]:
    msg = client.messages.create(model=model, max_tokens=4000, system=SYSTEM,
                                 messages=[{"role": "user", "content": build_prompt(question, texts)}])
    reply = "".join(b.text for b in msg.content if b.type == "text")
    return parse(reply, len(texts)), msg.usage


def grade_all(client, model: str, question: str, texts: list[str], workers: int = 4) -> tuple[list, list]:
    """Grades for every text, batched and run in parallel; also the usage of each call."""
    parts = [texts[i:i + BATCH] for i in range(0, len(texts), BATCH)]
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(parts)))) as ex:
        res = list(ex.map(lambda p: grade_batch(client, model, question, p), parts))
    return [g for gs, _ in res for g in gs], [u for _, u in res]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        req = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace"))
        question = str(req["question"])
        passages = [(str(p["id"]), str(p["text"])) for p in req["passages"]]
    except (ValueError, KeyError, TypeError):
        return 2
    if not passages:
        print("[]")
        return 0
    import anthropic

    grades, _ = grade_all(anthropic.Anthropic(), os.environ.get("VAULT_SEARCH_GRADE_MODEL", MODEL_DEFAULT),
                          question, [t for _, t in passages])
    print(json.dumps([{"id": pid, "g": g} for (pid, _), g in zip(passages, grades) if g is not None]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
