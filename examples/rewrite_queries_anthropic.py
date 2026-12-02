"""A rewrite command for `broad_search`: question on stdin -> search phrasings on stdout.

Point the server at it (no shell is involved; use the Python that has `anthropic` installed):

    VAULT_SEARCH_REWRITE_CMD="/path/to/python /path/to/examples/rewrite_queries_anthropic.py"
    VAULT_SEARCH_REWRITE_N=8          # how many phrasings (default 8)

Then a `broad_search` call that carries no `queries` gets them from here. It reads the key
from the environment variable ANTHROPIC_API_KEY and the model from
VAULT_SEARCH_REWRITE_MODEL (default: a small, cheap model). Any other command that follows the
same contract (stdin = question, stdout = one phrasing per line, exit 0) works as well, e.g. a
local model.

One call is about 1.3k tokens. The question leaves your machine: do not use this with a
question that contains patient data.
"""
import os
import re
import sys

N_DEFAULT = 8
MODEL_DEFAULT = "claude-haiku-5-5"
SYSTEM = "You write search queries. Reply only with the queries, one per line, nothing else."
PROMPT = (
    "A physician wants to find ALL passages relevant to the question below in a medical library (English "
    "textbooks and clinical guidelines, Chinese/English lecture notes, the physician's own notes in Traditional "
    "Chinese). Write {n} different search queries for a semantic search engine that together cover the question: "
    "use English medical terms and Traditional Chinese wording, synonyms, the underlying conditions, mechanisms and "
    "management angles. One query per line, no numbering.\n\nQUESTION: {q}")


def build_prompt(question: str, n: int = N_DEFAULT) -> str:
    return PROMPT.format(n=n, q=question.strip())


def parse(text: str, n: int = N_DEFAULT) -> list[str]:
    """One phrasing per line; bullets and numbering stripped, blank lines dropped."""
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip() for ln in text.splitlines()]
    return [ln for ln in lines if ln][:n]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    question = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
    if not question:
        return 2
    n = int(os.environ.get("VAULT_SEARCH_REWRITE_N", N_DEFAULT))
    import anthropic

    msg = anthropic.Anthropic().messages.create(
        model=os.environ.get("VAULT_SEARCH_REWRITE_MODEL", MODEL_DEFAULT), max_tokens=600, system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(question, n)}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    print("\n".join(parse(text, n)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
