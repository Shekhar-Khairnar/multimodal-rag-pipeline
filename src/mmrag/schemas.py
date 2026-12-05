"""Structured response returned by the RAG pipeline (used by the UI, API and evaluation)."""

from pydantic import BaseModel


class Source(BaseModel):
    number: int  # citation number used in the answer, e.g. [1]
    source: str  # file name
    page: int
    modality: str  # "text" | "table" | "visual"
    score: float  # retrieval similarity
    chunk_id: str
    content: str
    image_path: str | None = None  # set for visuals


class RAGResponse(BaseModel):
    question: str  # as typed by the user
    rewritten_question: str  # standalone version that was answered
    search_queries: list[str]  # queries sent to retrieval
    answer: str
    route: str  # "text" (text LLM) or "visual" (VLM with the original images)
    model: str
    sources: list[Source]
    grounded: bool | None = None  # groundedness check result; None = not checked or not verified
    unsupported_claims: list[str] = []  # claims the check could not find in the sources
    steps: list[str] = []  # workflow steps that ran, in order (e.g. a retry or a revision)
    timings: dict[str, float]  # seconds per step, plus total
    usage: dict  # token counts summed over all LLM calls
