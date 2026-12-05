"""Building blocks for answer generation: modality routing, prompts with images, and
the groundedness check. The workflow that connects them is in graph.py.

Route selection:
  * "text":   no charts/figures were retrieved -> the text LLM answers from the context.
  * "visual": at least one chart/figure was retrieved -> the VLM receives the context
              AND the original images, so it can read values the summary may have missed.
"""

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from mmrag.config import PROJECT_ROOT, get_settings
from mmrag.generation.prompts import CHECK_PROMPT, CHECK_SYSTEM_PROMPT, USER_PROMPT
from mmrag.ingestion.image_utils import image_to_data_uri
from mmrag.llm import get_llm, invoke_hedged, text_llm, vision_llm
from mmrag.retrieval.retriever import format_context
from mmrag.schemas import Source


class GroundingCheck(BaseModel):
    grounded: bool
    unsupported_claims: list[str]


def choose_route(docs: list[Document]) -> str:
    return "visual" if any(d.metadata["modality"] == "visual" for d in docs) else "text"


def route_llm(route: str) -> tuple[ChatOpenAI, str]:
    """The model for a route, and its name."""
    settings = get_settings()
    if route == "visual":
        return vision_llm(), settings.vision_model
    return text_llm(), settings.text_model


def build_message(question: str, docs: list[Document]) -> HumanMessage:
    """User message with the numbered context, plus the original image of each visual source."""
    content = [{"type": "text", "text": USER_PROMPT.format(context=format_context(docs), question=question)}]

    for number, doc in enumerate(docs, start=1):
        if doc.metadata["modality"] == "visual":
            content.append({"type": "text", "text": f"Image for source [{number}]:"})
            data_uri = image_to_data_uri(PROJECT_ROOT / doc.metadata["image_path"])
            content.append({"type": "image_url", "image_url": {"url": data_uri}})

    return HumanMessage(content=content)


def check_grounding(question: str, docs: list[Document], answer: str, route: str) -> tuple[GroundingCheck | None, dict]:
    """Ask the route's model whether every claim in the answer is supported by the sources.

    The checker sees the same context and images as the answering model, so values
    read from a chart are not wrongly flagged. Returns (None, {}) if the check fails
    or times out, meaning "not verified".
    """
    settings = get_settings()
    model = settings.vision_model if route == "visual" else settings.text_model
    chain = get_llm(model, max_retries=0).with_structured_output(GroundingCheck, method="json_schema", include_raw=True)
    messages = [
        SystemMessage(CHECK_SYSTEM_PROMPT),
        build_message(question, docs),
        HumanMessage(CHECK_PROMPT.format(answer=answer)),
    ]
    try:
        result = invoke_hedged(chain, messages, settings.llm_hedge_after, settings.check_timeout)
    except Exception:  # timeout or API error
        return None, {}
    return result["parsed"], result["raw"].usage_metadata or {}


def to_source(number: int, doc: Document) -> Source:
    meta = doc.metadata
    return Source(
        number=number,
        source=meta["source"],
        page=int(meta["page"]),
        modality=meta["modality"],
        score=meta["score"],
        chunk_id=meta["chunk_id"],
        content=doc.page_content,
        image_path=meta.get("image_path"),
    )


def token_counts(usage: dict) -> dict:
    """Keep only the token totals from a model's usage report."""
    return {key: usage.get(key, 0) for key in ("input_tokens", "output_tokens", "total_tokens")}
