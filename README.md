<div align="center">

# Multimodal RAG

**Ask questions about PDFs that mix text, tables and charts. Get answers with citations, checked against the sources.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-workflow-1C3C3C)
![Pinecone](https://img.shields.io/badge/Pinecone-vector%20search-000000)
![Streamlit](https://img.shields.io/badge/Streamlit-chat%20UI-FF4B4B?logo=streamlit&logoColor=white)

</div>

![How the system works: PDFs are parsed, charts are described by a vision model, content is chunked and indexed in Pinecone and BM25. Each question is rewritten, searched with hybrid retrieval and reranking, answered by a text or vision model, and checked against the sources.](docs/architecture.png)

## What it does

| | |
|---|---|
| **Reads the hard parts of a PDF** | Tables are rebuilt from word positions, so values like `$1,240.0` stay intact. Charts are found even when they are vector drawings, and two-column pages are read in the right order. |
| **Finds the right evidence** | Dense search (Pinecone) and keyword search (BM25) run together, their results are merged with Reciprocal Rank Fusion, and a cross-encoder reranks them. |
| **Answers from charts** | Charts are indexed through text summaries. When a chart is retrieved, a vision model looks at the original image to answer. |
| **Handles real questions** | Follow-ups like "and its margin?" are rewritten to stand alone, and questions about several companies are split into one search per fact. |
| **Checks itself** | If the evidence looks weak, it searches again with new queries. After answering, an LLM checks every claim against the sources, and the answer is revised once if needed. |
| **Is measured at every stage** | A labeled set of 51 questions scores extraction, retrieval, generation and the LLM judge separately, so each failure is traced to the stage that caused it. |

## Results

On 51 hand-labeled questions over 7 PDFs (16 pages, 82 chunks):

| Stage | Metric | Score |
|---|---|---|
| Extraction | Answer facts present in the index | **1.00** |
| Retrieval | Evidence recall in the top 3 / MRR | **0.97** / 0.89 |
| Generation | Accuracy when given the right sources directly | **94%** |
| End to end | Answer accuracy | **98%** (50/51) |
| Speed | Median time per answer | **3.0 s** |

<details>
<summary><b>How each change moved the numbers</b></summary>

<br>

| Change | Before → after | Questions |
|---|---|---|
| Dense search → hybrid search + reranker | accuracy 70% → 89%, recall 0.72 → 0.93 (McNemar p ≈ 0.016) | 37 |
| Query rewriting and splitting | accuracy 90% → 95%, cross-document 40% → 80% | 40 |
| Reranker comparison, picked `mxbai-rerank-base-v1` | MRR 0.85 → 0.93 | 41 |
| Backup requests for slow LLM calls | rewrite timeouts 17 → 1 | 40 |
| Two-column reading order | text recall 0.93 → 1.00 | 15 |

The question set grew over time, so compare numbers only within a row. Every run is saved in [`evals/results/`](evals/results).

</details>

## Quick start

Requires Python 3.10+, an [OpenRouter](https://openrouter.ai/settings/keys) key and a [Pinecone](https://app.pinecone.io) key.
Embeddings and reranking run locally (a GPU helps but is not required).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
cp .env.example .env                                # then add your keys and model IDs
```

```bash
python scripts/ingest.py               # parse the PDFs in data/raw and build the index
streamlit run app/streamlit_app.py     # open the chat app
```

Each answer in the app shows its route (text or visual), whether it passed the check, the search queries used, and every source with its page and score.

<details>
<summary><b>Ask from the command line</b></summary>

<br>

```bash
python -m mmrag.generation.graph "Which campus region has the highest PUE?"
```

Prints the answer, the workflow steps that ran, the sources and the timings.

</details>

## How it works

<details>
<summary><b>The answering workflow (LangGraph)</b></summary>

<br>

```mermaid
flowchart LR
    Q([Question]) --> R[Rewrite]
    R --> S[Retrieve]
    S -- "best score ≥ 0.2" --> G[Generate]
    S -- "weak evidence" --> RS[Retry search] --> G
    G --> C{Check}
    C -- "unsupported claims" --> G
    C -- "grounded" --> A([Answer])
```

Each corrective step runs at most once, so the workflow always ends. They are prompt-based and borrow ideas from Corrective RAG and Self-RAG. Print the live graph with `python -m mmrag.generation.graph --diagram`.

</details>

<details>
<summary><b>Ingestion details</b></summary>

<br>

- **Text:** PyMuPDF text blocks. A page counts as two-column when at least 25% of its text sits fully on each side of the center; those pages are read left column first.
- **Tables:** cells are rebuilt from word coordinates. Each chunk holds 3 rows plus the header, and keeps the whole table as its parent, so a hit on one row group sends the full table to the model.
- **Visuals:** raster images and vector chart regions are rendered to PNG. A vision model writes a summary for search; summaries are cached by image hash.
- **Index:** `all-MiniLM-L6-v2` embeddings in Pinecone, plus a local BM25 index over the same chunks.

</details>

<details>
<summary><b>Evaluation</b></summary>

<br>

```bash
python evals/run_evals.py --label baseline                  # full pipeline
python evals/run_evals.py --label r --retrieval-only        # retrieval scores only, no LLM calls for answers
python evals/run_evals.py --label oracle --oracle           # generation with perfect retrieval
python evals/run_evals.py --label judged --judge-runs 3     # grade each answer 3 times
python evals/judge_agreement.py score                       # compare the LLM judge with hand labels
```

Each question in [`qa.jsonl`](data/ground_truth/qa.jsonl) lists the exact strings its answer depends on (for example `"1.14"`), so retrieval is scored at chunk level and the labels survive changes to chunking. A failed question gets a `failure_stage`: extraction, retrieval or generation.

</details>

<details>
<summary><b>Project layout</b></summary>

<br>

```
src/mmrag/
  ingestion/    PDF parsing, chart detection, vision summaries
  indexing/     Pinecone index
  retrieval/    hybrid search, BM25, reranker, query rewriting
  generation/   LangGraph workflow, prompts, answer routing
  config.py     all settings (overridable in .env)
app/            Streamlit chat app
scripts/        ingestion entry point
evals/          evaluation runner, judge agreement, saved results
data/           source PDFs and the labeled question set
```

</details>

## Limitations

- The documents are synthetic reports about fictional companies, and 51 questions is a small test set. The numbers show which changes helped here, not how the system does on any PDF.
- Scanned PDFs without a text layer are not supported (no OCR).
- The two-column rule handles two equal columns. Three columns or sidebars need a better layout rule.
- Superlative questions over a table ("which site has the lowest...") can lose the table to text chunks in the top 3. This is the one end-to-end failure.
