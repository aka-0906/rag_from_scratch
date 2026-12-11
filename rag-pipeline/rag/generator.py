import os

from .chunker import Chunk

PROMPT = """Answer the question using ONLY the context below. Cite sources as [n].
If the answer is not in the context, say you don't know.

Context:
{context}

Question: {question}
Answer:"""


def build_prompt(question: str, hits: list[tuple[Chunk, float]]) -> str:
    context = "\n\n".join(f"[{i + 1}] ({c.source}) {c.text}" for i, (c, _) in enumerate(hits))
    return PROMPT.format(context=context, question=question)


def generate(question: str, hits: list[tuple[Chunk, float]]) -> str:
    """Call an LLM if an API key is set; otherwise fall back to an extractive answer."""
    prompt = build_prompt(question, hits)
    if os.getenv("ANTHROPIC_API_KEY"):
        import anthropic
        client = anthropic.Anthropic()
        msg = client.messages.create(
            model=os.getenv("RAG_MODEL", "claude-haiku-5-5"),
            max_tokens=400,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        resp = OpenAI().chat.completions.create(
            model=os.getenv("RAG_MODEL", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content
    best, _ = hits[0]
    return f"(extractive, no LLM key set) {best.text} [1]"
