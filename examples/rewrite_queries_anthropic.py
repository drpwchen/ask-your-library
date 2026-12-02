"""A rewrite command for `broad_search`: question on stdin -> search phrasings (and literal terms) on stdout.

Point the server at it (no shell is involved; use the Python that has `anthropic` installed):

    VAULT_SEARCH_REWRITE_CMD="/path/to/python /path/to/examples/rewrite_queries_anthropic.py"
    VAULT_SEARCH_REWRITE_N=8          # how many phrasings (default 8)

Then a `broad_search` call that carries no `queries` gets them from here. It reads the key
from the environment variable ANTHROPIC_API_KEY and the model from
VAULT_SEARCH_REWRITE_MODEL (default: a small, cheap model). Any other command that follows the
same contract (stdin = question, stdout = one phrasing per line, exit 0) works as well, e.g. a
local model.

The same call also asks for the words a relevant passage would literally contain; they come back
on one extra line, `terms: word | word | ...`. The server hands them to its lexical sweep
(ripgrep over the corpus folders; needs `rg` on PATH or VAULT_SEARCH_RG), which finds passages
that semantic search ranks low. A command that prints no `terms:` line just gets no sweep.

One call is about 1.5k tokens. The question leaves your machine: do not use this with a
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
    "management angles. One query per line, no numbering.\n\n"
    "Then add ONE last line that starts with `terms:` and lists 10-25 words a passage answering the question would "
    "LITERALLY contain, separated by ` | ` (they go to an exact, case-insensitive text search): English technical "
    "terms, eponyms and abbreviations, common synonyms and spelling variants, the Traditional Chinese terms, the "
    "named conditions, tests, structures or treatments the answer would mention. Each 1-4 words, specific enough "
    "that it rarely appears in unrelated passages (no generic words like \"treatment\", \"patient\" or \"pain\" "
    "alone).\n\nQUESTION: {q}")


def build_prompt(question: str, n: int = N_DEFAULT) -> str:
    return PROMPT.format(n=n, q=question.strip())


def parse(text: str, n: int = N_DEFAULT) -> list[str]:
    """One phrasing per line; bullets and numbering stripped, blank lines and the `terms:` line dropped."""
    body = [ln for ln in text.splitlines() if not TERMS_LINE.match(ln)]
    lines = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip() for ln in body]
    return [ln for ln in lines if ln][:n]


TERMS_LINE = re.compile(r"^\s*terms?\s*[:：]", re.IGNORECASE)


def parse_terms(text: str) -> list[str]:
    """The words of the `terms:` line(s), as the server's lexical sweep reads them."""
    out = []
    for ln in text.splitlines():
        if TERMS_LINE.match(ln):
            out += [t.strip() for t in re.split(r"[|;]", ln.split(":", 1)[-1] if ":" in ln else ln.split("：", 1)[-1])
                    if t.strip()]
    return out


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    question = sys.stdin.buffer.read().decode("utf-8", errors="replace").strip()
    if not question:
        return 2
    n = int(os.environ.get("VAULT_SEARCH_REWRITE_N", N_DEFAULT))
    import anthropic

    # max_tokens leaves room for a model that thinks first: a small cap can end the reply before any text
    msg = anthropic.Anthropic().messages.create(
        model=os.environ.get("VAULT_SEARCH_REWRITE_MODEL", MODEL_DEFAULT), max_tokens=2000, system=SYSTEM,
        messages=[{"role": "user", "content": build_prompt(question, n)}])
    text = "".join(b.text for b in msg.content if b.type == "text")
    print("\n".join(parse(text, n)))
    terms = parse_terms(text)
    if terms:
        print("terms: " + " | ".join(terms))
    return 0


if __name__ == "__main__":
    sys.exit(main())
