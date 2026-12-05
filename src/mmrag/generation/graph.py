"""Question answering as a LangGraph workflow with two corrective steps.

    rewrite -> retrieve --(weak evidence?)--> retry_search --> generate -> check --(unsupported claims?)--> generate -> check
                       \--(strong evidence)--------------------> generate -> check --(grounded)--> END

Corrective steps, prompt-based and inspired by Corrective RAG and Self-RAG.
Each runs at most once, so the workflow always ends.
  * retry_search  If the best reranker score is below a threshold, the evidence is
                  probably missing. Different search queries are written, and the
                  attempt with the stronger evidence is kept.
  * check         An LLM verifies that every claim in the answer is supported by the
                  sources. An unsupported answer is regenerated once with that feedback;
                  if it still fails, it is returned marked as not grounded.
"""

import time
from functools import wraps
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from mmrag.config import get_settings
from mmrag.generation.prompts import REVISE_PROMPT, SYSTEM_PROMPT
from mmrag.generation.rag import build_message, check_grounding, choose_route, route_llm, to_source, token_counts
from mmrag.retrieval.query_rewriter import plan_queries
from mmrag.retrieval.retriever import retrieve_many
from mmrag.schemas import RAGResponse

NOT_FOUND = "not found in the documents"


def add_values(old: dict, new: dict) -> dict:
    """Reducer: sum numbers per key, so timings and token counts add up across steps."""
    return {key: old.get(key, 0) + new.get(key, 0) for key in old.keys() | new.keys()}


def add_items(old: list, new: list) -> list:
    """Reducer: append, so each step adds its name to the trace."""
    return old + new


class State(TypedDict, total=False):
    """Data passed between steps. Each step returns only the fields it changes."""

    question: str  # as typed by the user
    history: list[dict]
    k: int | None
    standalone: str  # question rewritten to be understandable without the history
    search_queries: list[str]
    docs: list[Document]
    answer: str
    route: str
    model: str
    revised: bool  # True after the answer was regenerated once
    grounded: bool | None
    unsupported: list[str]
    # Annotated fields are combined with a reducer instead of being overwritten.
    timings: Annotated[dict, add_values]
    usage: Annotated[dict, add_values]
    steps: Annotated[list, add_items]


def step(name: str):
    """Decorator: record each step's name and duration in the state."""
    def decorate(node):
        @wraps(node)
        def run(state: State) -> dict:
            start = time.perf_counter()
            update = node(state)
            return {**update, "timings": {name: time.perf_counter() - start}, "steps": [name]}
        return run
    return decorate


def best_score(docs: list[Document]) -> float:
    return max((d.metadata["score"] for d in docs), default=0.0)


# ---- Steps ----

@step("rewrite")
def rewrite(state: State) -> dict:
    plan, usage = plan_queries(state["question"], state.get("history"))
    return {"standalone": plan.question, "search_queries": plan.search_queries, "usage": token_counts(usage)}


@step("retrieve")
def retrieve(state: State) -> dict:
    return {"docs": retrieve_many(state["search_queries"], state.get("k"))}


@step("retry_search")
def retry_search(state: State) -> dict:
    plan, usage = plan_queries(state["standalone"], failed_queries=state["search_queries"])
    docs = retrieve_many(plan.search_queries, state.get("k"))
    update = {"usage": token_counts(usage)}
    if best_score(docs) > best_score(state["docs"]):  # keep the attempt with stronger evidence
        update.update(docs=docs, search_queries=plan.search_queries)
    return update


@step("generate")
def generate(state: State) -> dict:
    route = choose_route(state["docs"])
    llm, model = route_llm(route)
    messages = [SystemMessage(SYSTEM_PROMPT), build_message(state["standalone"], state["docs"])]
    revising = state.get("grounded") is False  # only set by a failed check
    if revising:  # second attempt: show the model its previous answer and what was unsupported
        claims = "\n".join(f"- {c}" for c in state.get("unsupported", [])) or "- (not specified)"
        messages += [AIMessage(state["answer"]), HumanMessage(REVISE_PROMPT.format(claims=claims))]
    reply = llm.invoke(messages)
    return {
        "answer": reply.content.strip(),
        "route": route,
        "model": model,
        "revised": revising,
        "usage": token_counts(reply.usage_metadata or {}),
    }


@step("check")
def check(state: State) -> dict:
    # A full abstention makes no claims to verify. (A partial answer that mentions
    # "not found" for one item still has claims, so only the start is checked.)
    if state["answer"].lower().startswith(NOT_FOUND):
        return {"grounded": None, "unsupported": []}
    result, usage = check_grounding(state["standalone"], state["docs"], state["answer"], state["route"])
    if result is None:  # check failed or timed out
        return {"grounded": None, "unsupported": [], "usage": token_counts(usage)}
    return {"grounded": result.grounded, "unsupported": result.unsupported_claims, "usage": token_counts(usage)}


# ---- Decisions (conditional edges) ----

def after_retrieve(state: State) -> str:
    settings = get_settings()
    # The threshold only makes sense for reranker scores (other stages use other scales).
    weak = settings.rerank and best_score(state["docs"]) < settings.retry_score_threshold
    return "retry_search" if settings.corrective_retry and weak else "generate"


def after_generate(state: State) -> str:
    return "check" if get_settings().groundedness_check else END


def after_check(state: State) -> str:
    return "generate" if state.get("grounded") is False and not state.get("revised") else END


def build_graph():
    graph = StateGraph(State)
    graph.add_node("rewrite", rewrite)
    graph.add_node("retrieve", retrieve)
    graph.add_node("retry_search", retry_search)
    graph.add_node("generate", generate)
    graph.add_node("check", check)

    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_conditional_edges("retrieve", after_retrieve, ["retry_search", "generate"])
    graph.add_edge("retry_search", "generate")
    graph.add_conditional_edges("generate", after_generate, ["check", END])
    graph.add_conditional_edges("check", after_check, ["generate", END])
    return graph.compile()


GRAPH = build_graph()


def ask_rag(question: str, history: list[dict] | None = None, k: int | None = None) -> RAGResponse:
    """Answer a question, using earlier chat messages to resolve follow-ups.

    history: earlier messages as {"role": "user" | "assistant", "content": str}.
    """
    start = time.perf_counter()
    state = GRAPH.invoke({"question": question, "history": history or [], "k": k})
    timings = {name: round(seconds, 2) for name, seconds in state["timings"].items()}
    timings["total"] = round(time.perf_counter() - start, 2)

    return RAGResponse(
        question=question,
        rewritten_question=state["standalone"],
        search_queries=state["search_queries"],
        answer=state["answer"],
        route=state["route"],
        model=state["model"],
        sources=[to_source(i, d) for i, d in enumerate(state["docs"], start=1)],
        grounded=state.get("grounded"),
        unsupported_claims=state.get("unsupported", []),
        steps=state["steps"],
        timings=timings,
        usage=state["usage"],
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--diagram"]:  # print the workflow as a Mermaid diagram
        print(GRAPH.get_graph().draw_mermaid())
        raise SystemExit

    response = ask_rag(" ".join(sys.argv[1:]) or "Which campus region has the highest PUE?")
    print(response.answer)
    print(f"\nsteps={response.steps}  grounded={response.grounded}  unsupported={response.unsupported_claims}")
    print(f"search queries={response.search_queries}")
    print(f"route={response.route}  model={response.model}  timings={response.timings}")
    for s in response.sources:
        print(f"  [{s.number}] {s.score:.3f}  {s.modality:6}  p{s.page}  {s.source}")
