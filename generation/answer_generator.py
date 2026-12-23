from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GenerationResult:
    answer: str
    mode: str


class AnswerGenerator:
    """Grounded answer generation with a deterministic evidence-only fallback."""

    def __init__(self, settings):
        self.settings = settings
        self.client = None
        self.provider = None
        if getattr(settings, "gemini_api_key", None):
            try:
                from google import genai
                self.client = genai.Client(api_key=settings.gemini_api_key)
                self.provider = "gemini"
            except Exception:
                self.client = None
        if self.client is None and settings.anthropic_api_key:
            try:
                import anthropic
                self.client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
                self.provider = "anthropic"
            except Exception:
                self.client = None

    def generate(self, question: str, evidence: list, route: str) -> GenerationResult:
        if not evidence:
            return GenerationResult(
                "I could not find supporting information for this question in the uploaded document.",
                "no_evidence",
            )

        if self.client is not None:
            context = "\n\n".join(
                f"[E{idx} | Page {item.page_number} | {item.chunk_type} | {item.section}]\n{item.content}"
                for idx, item in enumerate(evidence, start=1)
            )
            prompt = f"""Answer the user's question using ONLY the evidence below.
Do not use outside knowledge or invent missing facts. If evidence is insufficient,
say so explicitly. Preserve units and distinguish values that refer to different
metrics or periods. Cite every factual statement using [E1], [E2], etc.

Query type: {route}
Question: {question}

Evidence:
{context}
"""
            try:
                if self.provider == "gemini":
                    response = self.client.models.generate_content(
                        model=self.settings.gemini_model,
                        contents=prompt,
                    )
                    answer = (getattr(response, "text", None) or "").strip()
                    mode = "gemini_grounded"
                else:
                    response = self.client.messages.create(
                        model=self.settings.anthropic_model,
                        max_tokens=900,
                        temperature=0,
                        messages=[{"role": "user", "content": prompt}],
                    )
                    answer = "\n".join(
                        block.text for block in response.content if getattr(block, "type", None) == "text"
                    ).strip()
                    mode = "anthropic_grounded"
                if answer:
                    return GenerationResult(answer, mode)
            except Exception:
                # Keep the application usable when the external model is unavailable.
                pass

        return GenerationResult(self._extractive_answer(question, evidence), "extractive_fallback")

    @staticmethod
    def _extractive_answer(question: str, evidence: list) -> str:
        import re
        from textutil import tokenize

        query_terms = set(tokenize(question))
        candidates = []
        for item in evidence:
            for sentence in re.split(r"(?<=[.!?])\s+", item.content):
                sentence = sentence.strip()
                terms = set(tokenize(sentence))
                overlap = len(query_terms & terms)
                if sentence and overlap:
                    candidates.append((overlap, sentence, item.page_number))
        candidates.sort(key=lambda row: row[0], reverse=True)
        selected, seen = [], set()
        for _score, sentence, page in candidates:
            key = sentence.casefold()
            if key in seen:
                continue
            seen.add(key)
            selected.append(f"{sentence} [Page {page}]")
            if len(selected) == 4:
                break
        if not selected:
            return "I found related passages, but they do not contain a sentence that directly answers the question. Review the cited evidence below."
        return "\n\n".join(selected)
