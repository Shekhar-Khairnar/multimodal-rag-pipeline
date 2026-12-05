"""Extract narrative text and tables from PDF pages as LangChain Documents.

Each page produces:
  * text Documents  - the page's paragraphs, split into ~700-character chunks (modality="text")
  * table Documents - each table, split into small row groups as Markdown (modality="table").
                      Each row group also carries the whole table in metadata["parent_content"],
                      so retrieval can search small chunks but answer from the full table.

Every chunk starts with a line naming its source document and page, so a chunk
such as "Gross Profit | $508.4" stays tied to the right document when it is
retrieved on its own.

Example table chunk:
    Table from "Annual Report 2025", page 4 (rows 1-3 of 10):
    | Metric ($M) | FY2024 | FY2025 |
    | --- | --- | --- |
    | Revenue | $1,780.0 | $2,460.0 |
    ...

Charts and images are handled in image_utils.py.

Positions on a page are bounding boxes: (x0, y0, x1, y1), the top-left and
bottom-right corners of a rectangle.
"""

import re
from pathlib import Path

import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Chunk sizes are chosen to fit the embedding model's input limit
# (all-MiniLM-L6-v2 truncates after 256 tokens).
# Numeric table cells use many tokens each, so table chunks hold only a few rows.
ROWS_PER_CHUNK = 3

# Splits at paragraph breaks first, then line breaks, then spaces. The overlap
# repeats the end of each chunk at the start of the next, so a sentence cut at
# a boundary still appears whole in one of the two chunks.
TEXT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)

# A page counts as two-column when at least this share of its text lies entirely
# on each side of the page center (single-column pages are close to 0).
MIN_COLUMN_SHARE = 0.25

# Default text flags, minus ligature preservation: "ﬁ" is returned as "fi",
# so words like "fiscal" match keyword search.
TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES


def _inside(bbox, rect) -> bool:
    """True if the center of bbox lies inside rect.

    Using the center tolerates words that slightly overflow a cell border.
    """
    center_x = (bbox[0] + bbox[2]) / 2
    center_y = (bbox[1] + bbox[3]) / 2
    return rect.x0 <= center_x <= rect.x1 and rect.y0 <= center_y <= rect.y1


def _cell_text(words, cell) -> str:
    """Return the text of one table cell, built from the words positioned inside it.

    PyMuPDF's built-in table text extraction can reorder characters in
    formatted numbers (e.g. "$1,240.0" -> "$12400\\n, .") and drop spaces in
    headers, so cells are rebuilt from word positions instead.

    words: tuples from page.get_text("words"):
           (x0, y0, x1, y1, word, block_no, line_no, word_no)
    cell:  the cell's bbox, or None for an empty/merged cell
    """
    if cell is None:
        return ""
    cell_rect = pymupdf.Rect(cell)
    return " ".join(w[4] for w in words if _inside(w[:4], cell_rect))


def _markdown(header, rows) -> str:
    """Format a header row and data rows as a Markdown table."""
    all_rows = [header, ["---"] * len(header)] + rows
    return "\n".join("| " + " | ".join(row) + " |" for row in all_rows)


def _is_two_column(blocks, page_width: float) -> bool:
    """True if a large share of the text lies entirely left and entirely right of the page center.

    On a single-column page, most paragraphs cross the center line. On a
    two-column page, almost none do.
    """
    center = page_width / 2
    total = sum(len(b[4]) for b in blocks) or 1
    left = sum(len(b[4]) for b in blocks if b[2] <= center)
    right = sum(len(b[4]) for b in blocks if b[0] >= center)
    return left / total >= MIN_COLUMN_SHARE and right / total >= MIN_COLUMN_SHARE


def _column_order(blocks, page_width: float) -> list:
    """Reorder top-to-bottom blocks so the left column is read before the right column.

    A block that crosses the center (a title or a full-width paragraph) ends the
    current column section: the columns above it are read first, then the block.
    A paragraph that continues from the bottom of the left column to the top of
    the right column becomes two neighboring blocks, so it stays in one chunk.
    """
    center = page_width / 2
    ordered, left, right = [], [], []
    for block in blocks:
        if block[2] <= center:
            left.append(block)
        elif block[0] >= center:
            right.append(block)
        else:  # full width
            ordered += left + right + [block]
            left, right = [], []
    return ordered + left + right


def doc_metadata(pdf: pymupdf.Document, path: Path) -> dict:
    """Metadata shared by every chunk from one PDF.

    source:    file name, used for citations
    doc_id:    file name as a lowercase slug, used for vector IDs and evaluation
    doc_title: title from the PDF's metadata, falling back to the file name
    """
    doc_id = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    title = pdf.metadata.get("title") or path.stem.replace("_", " ")
    return {"source": path.name, "doc_id": doc_id, "doc_title": title}


def table_documents(header: list[str], rows: list[list[str]], meta: dict, page_no: int, table_no: int) -> list[Document]:
    """Split one table into small row groups, each carrying the whole table (small-to-big retrieval)."""
    table_id = f"{meta['doc_id']}::p{page_no}::t{table_no}"
    full_table = f'Table from "{meta["doc_title"]}", page {page_no} (all {len(rows)} rows):\n' + _markdown(header, rows)

    docs = []
    for start in range(0, len(rows), ROWS_PER_CHUNK):  # repeat the header in each row group
        chunk_rows = rows[start : start + ROWS_PER_CHUNK]
        end = start + len(chunk_rows)
        label = f'Table from "{meta["doc_title"]}", page {page_no} (rows {start + 1}-{end} of {len(rows)}):'
        docs.append(Document(
            page_content=label + "\n" + _markdown(header, chunk_rows),
            metadata={
                **meta,
                "page": page_no,
                "modality": "table",
                "chunk_id": f"{table_id}::r{start + 1}",
                "parent_id": table_id,
                "parent_content": full_table,
            },
        ))
    return docs


def text_documents(paragraphs: list[str], meta: dict, page_no: int) -> list[Document]:
    """Split a page's paragraphs (in reading order) into overlapping text chunks."""
    docs = []
    for i, chunk in enumerate(TEXT_SPLITTER.split_text("\n".join(paragraphs))):
        docs.append(Document(
            page_content=f'From "{meta["doc_title"]}", page {page_no}:\n{chunk}',
            metadata={
                **meta,
                "page": page_no,
                "modality": "text",
                "chunk_id": f"{meta['doc_id']}::p{page_no}::text{i}",
            },
        ))
    return docs


def parse_page(page: pymupdf.Page, meta: dict, exclude: list | None = None) -> list[Document]:
    """Return the text and table Documents for one page.

    meta:    dict from doc_metadata()
    exclude: rectangles (e.g. charts from image_utils.extract_visuals) whose
             text should not be included in the narrative text. Table areas
             are excluded automatically.

    Text is read top to bottom. On two-column pages, the left column is read
    before the right column (see _column_order).
    """
    page_no = page.number + 1  # PyMuPDF pages are 0-indexed
    words = page.get_text("words", flags=TEXT_FLAGS)
    skip_regions = list(exclude or [])
    docs = []

    # 1. Tables: find_tables() locates tables and cells; _cell_text() reads each cell.
    for table_no, table in enumerate(page.find_tables().tables):
        skip_regions.append(pymupdf.Rect(table.bbox))  # keep table text out of the narrative text

        header = [_cell_text(words, cell) for cell in table.header.cells]
        rows = [[_cell_text(words, cell) for cell in row.cells] for row in table.rows]
        if not table.header.external:
            rows = rows[1:]  # the header is also the first row of the table
        docs.extend(table_documents(header, rows, meta, page_no, table_no))

    # 2. Narrative text: text blocks (roughly paragraphs) outside tables and excluded regions.
    #    Block tuple: (x0, y0, x1, y1, text, block_no, block_type); block_type 0 = text, 1 = image.
    blocks = [
        b for b in page.get_text("blocks", sort=True, flags=TEXT_FLAGS)  # sort=True: top to bottom
        if b[6] == 0 and not any(_inside(b[:4], region) for region in skip_regions)
    ]
    if _is_two_column(blocks, page.rect.width):
        blocks = _column_order(blocks, page.rect.width)

    # Justified lines with wide word spacing come back split into one word per line,
    # each ending in a space ("recycling \npartner \n"); join those back into one line.
    paragraphs = [b[4].replace(" \n", " ").strip() for b in blocks]
    return text_documents(paragraphs, meta, page_no) + docs


def parse_pdf(pdf_path) -> list[Document]:
    """Extract text and table Documents from every page of a PDF."""
    path = Path(pdf_path)
    with pymupdf.open(path) as pdf:
        meta = doc_metadata(pdf, path)
        docs = []
        for page in pdf:
            docs.extend(parse_page(page, meta))
        return docs


if __name__ == "__main__":
    # Print every chunk extracted from the PDF given on the command line.
    import sys

    for doc in parse_pdf(sys.argv[1]):
        print("=" * 80)
        print(doc.metadata)
        print("-" * 80)
        print(doc.page_content)
