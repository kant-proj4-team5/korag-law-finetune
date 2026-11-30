"""Chunk all KoRAG PDFs with a Qwen token limit and no overlapping source text."""

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable


MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"

LAW_HEADER = re.compile(r"법제처\s+\d+\s+국가법령정보센터")
CASEBOOK_ID = "d_c11bcef7"
CASEBOOK_TITLE = "2023 상반기 법령해석 사례집(상)"

ARTICLE = re.compile(r"^제(\d+)조(?:의(\d+))?\s*\(")
CHAPTER = re.compile(r"^제\d+(?:장|절|관|편)(?:의\d+)?(?=\s|$)")
DELETED = re.compile(r"^제\d+조(?:의\d+)?\s*삭제(?:\s|$)")
NUMBER_ONLY = re.compile(r"^제\d+조(?:의\d+)?$")
BRACKET_HEADING = re.compile(r"^제\d+조(?:의\d+)?\s*\[.+\]$")
APPENDIX = re.compile(r"^\[(?:별표|별지|서식)")
PARAGRAPH = re.compile(r"^[①-⑳㉑-㉟]")
ITEM = re.compile(r"^[1-9]\d{0,2}(?:의[1-9]\d{0,2})?\.(?=\s|$)")
SUBITEM = re.compile(r"^[가-힣]\.(?=\s|$)")
TOC_LEADER = re.compile(r"·{4,}")
SENTENCE_END = re.compile(r"[다요까]\.[\"'”’」』)]*\s*$")
TokenCount = Callable[[str], int]


@dataclass(frozen=True)
class Line:
    page: int
    index: int
    text: str
    offset: int = 0


@dataclass
class Block:
    kind: str
    lines: list[Line] = field(default_factory=list)
    number: tuple[int, int] | None = None
    title: str | None = None
    page: int | None = None


def article_heading(text: str) -> tuple[tuple[int, int], str, str] | None:
    text = text.lstrip()
    match = ARTICLE.match(text)
    if match is None:
        return None

    number = (int(match[1]), int(match[2] or 0))
    depth = 1
    for i in range(match.end(), len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return number, text[match.end():i], text[i + 1:].strip()

    # 제목이 다음 줄로 넘어가도 조 번호를 경계로 사용한다.
    return number, text[match.end():].strip(), ""


def toc_pages(pages: list[dict]) -> set[int]:
    result = {1}
    for page in pages:
        if page["page"] == 1:
            if any(
                (heading := article_heading(line)) and heading[2]
                for line in page["text_clean"].splitlines()
            ):
                break
            continue

        lines = [
            line.strip()
            for line in page["text_clean"].splitlines()
            if line.strip()
        ]
        if not lines:
            continue

        for line in lines:
            heading = article_heading(line)
            if not (
                (heading and not heading[2])
                or NUMBER_ONLY.fullmatch(line)
                or DELETED.match(line)
                or BRACKET_HEADING.fullmatch(line)
                or CHAPTER.match(line)
            ):
                break
        else:
            result.add(page["page"])
            continue
        break

    return result


def page_blocks(
    pages: list[dict],
    toc: set[int],
    image_pages: set[int],
) -> list[Block]:
    blocks = []
    for page in pages:
        number = page["page"]
        lines = [
            Line(number, i, text)
            for i, text in enumerate(page["text_clean"].splitlines())
        ]
        if any(line.text.strip() for line in lines) or number in image_pages or number in toc:
            blocks.append(Block("toc" if number in toc else "page", lines, page=number))
    return blocks


def law_blocks(
    pages: list[dict],
    toc: set[int],
    image_pages: set[int],
) -> list[Block]:
    blocks: list[Block] = []
    current: Block | None = None

    for page in page_blocks(pages, toc, image_pages):
        if page.kind == "toc" or not any(line.text.strip() for line in page.lines):
            blocks.append(page)
            current = None
            continue

        for line in page.lines:
            text = line.text.lstrip()
            heading = article_heading(text)
            if heading:
                number, title, _ = heading
                current = Block("article", number=number, title=title)
            elif CHAPTER.match(text):
                current = Block("chapter")
            elif APPENDIX.match(text):
                current = Block("appendix")
            elif current is None or (current.kind == "page" and current.page != line.page):
                current = Block("page", page=line.page)

            if not blocks or blocks[-1] is not current:
                blocks.append(current)
            current.lines.append(line)

    return blocks


def joined(lines: list[Line]) -> str:
    return "\n".join(line.text for line in lines)


def split_long_line(line: Line, count: TokenCount, limit: int) -> list[Line]:
    """한 줄 자체가 한도를 넘으면 겹치지 않는 조각으로 자른다."""
    result = []
    start = 0
    while start < len(line.text):
        end = len(line.text)
        while count(line.text[start:end]) > limit:
            if end - start == 1:
                raise ValueError("A single character exceeds the token limit")
            end = start + (end - start) // 2
        result.append(Line(line.page, line.index, line.text[start:end], start))
        start = end
    return result


def split_lines(
    lines: list[Line],
    count: TokenCount,
    limit: int,
) -> list[list[Line]]:
    pieces: list[list[Line]] = []
    pending: list[Line] = []

    for line in lines:
        if count(line.text) > limit:
            if pending:
                pieces.append(pending)
                pending = []
            pieces.extend([part] for part in split_long_line(line, count, limit))
        else:
            if pending and count(joined([*pending, line])) > limit:
                pieces.append(pending)
                pending = []
            pending.append(line)

    if pending:
        pieces.append(pending)
    return pieces


def split_block(
    block: Block,
    count: TokenCount,
    limit: int | None,
    *,
    keep_toc: bool = True,
) -> list[list[Line]]:
    if limit is None or (keep_toc and block.kind == "toc") or count(joined(block.lines)) <= limit:
        return [block.lines]

    markers = ()
    if block.kind == "article":
        markers = (PARAGRAPH, ITEM, SUBITEM)
    elif block.kind in {"page", "toc"} and any(TOC_LEADER.search(line.text) for line in block.lines):
        markers = (ITEM,)
    return split_units(block.lines, count, limit, markers)


def split_units(
    lines: list[Line],
    count: TokenCount,
    limit: int,
    markers: tuple[re.Pattern, ...],
) -> list[list[Line]]:
    if count(joined(lines)) <= limit:
        return [lines]

    groups: list[list[Line]] = [[]]
    if markers:
        marker, *remaining = markers
        for line in lines:
            if groups[-1] and marker.match(line.text.lstrip()):
                groups.append([])
            groups[-1].append(line)
        return [
            part
            for group in groups
            for part in split_units(group, count, limit, tuple(remaining))
        ]

    for line in lines:
        if groups[-1] and SENTENCE_END.search(groups[-1][-1].text):
            groups.append([])
        groups[-1].append(line)
    return [
        piece
        for group in groups
        for piece in split_lines(group, count, limit)
    ]


def search_heading(
    doc: str,
    art_no: str | None = None,
    art_title: str | None = None,
) -> str:
    return " ".join(value for value in (Path(doc).stem, art_no, art_title) if value)


def pack_for_budget(
    block: Block,
    count: TokenCount,
    limit: int,
) -> list[list[Line]]:
    packed: list[list[Line]] = []
    for part in split_block(block, count, limit, keep_toc=False):
        # 같은 원본 줄에서 잘라 낸 조각 사이의 경계를 유지한다.
        if (
            packed
            and part
            and not part[0].offset
            and count(joined([*packed[-1], *part])) <= limit
        ):
            packed[-1].extend(part)
        else:
            packed.append(part)
    return packed


def verify_lines(
    pages: list[dict],
    emitted: list[Line],
    excluded: set[int],
    chunks: list[dict],
) -> dict:
    expected = {
        (page["page"], index): text
        for page in pages
        if page["page"] not in excluded
        for index, text in enumerate(page["text_clean"].splitlines())
        if text.strip()
    }
    rebuilt: dict[tuple[int, int], str] = {}
    split_source_lines = set()
    duplicate_or_overlap = 0
    in_order = True
    previous = (0, -1, -1)

    for line in emitted:
        key = (line.page, line.index)
        position = (*key, line.offset)
        in_order = in_order and previous < position
        previous = position
        if key not in expected:
            continue
        if line.offset:
            split_source_lines.add(key)
        prior = rebuilt.get(key, "")
        if line.offset != len(prior):
            duplicate_or_overlap += 1
        rebuilt[key] = prior + line.text

    lost = sum(rebuilt.get(key) != value for key, value in expected.items())
    return {
        "source_lines": len(expected),
        "line_loss_or_change": lost,
        "duplicate_or_overlap": duplicate_or_overlap,
        "ordered": in_order,
        "split_source_lines": len(split_source_lines),
        "max_tokens": max((chunk["n_tokens"] for chunk in chunks), default=0),
    }


def token_counter(
    local: Path | None,
    *,
    model: str = MODEL,
    revision: str = REVISION,
    expected_hash: str = TOKENIZER_SHA256,
):
    from tokenizers import Tokenizer

    if local is None:
        from huggingface_hub import hf_hub_download

        local = Path(hf_hub_download(model, "tokenizer.json", revision=revision))

    if sha256(local.read_bytes()).hexdigest() != expected_hash:
        raise ValueError(f"{local}: tokenizer SHA-256 does not match {model}@{revision}")

    tokenizer = Tokenizer.from_file(str(local))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_pdf(path: Path) -> tuple[dict, set[int]]:
    import pymupdf

    pages, images = [], set()
    title = CASEBOOK_TITLE if path.stem == CASEBOOK_ID else ""
    split = path.parent.name
    if split not in {"train", "val"}:
        raise ValueError(f"{path}: expected a train/ or val/ parent directory")

    with pymupdf.open(path) as pdf:
        for page in pdf:
            number = page.number + 1
            lines = page.get_text("text").splitlines()

            if len(lines) > 1 and LAW_HEADER.fullmatch(lines[0].strip()):
                title = title or lines[1].strip()
                lines = lines[2:]

            pages.append({"page": number, "text_clean": "\n".join(lines)})
            if page.get_image_info():
                images.add(number)

        title = title or pdf.metadata.get("title") or path.stem

    doc_type = next(
        (kind for kind in ("시행규칙", "시행령", "규칙", "법률") if title.endswith(kind)),
        "법령",
    )
    if path.stem == CASEBOOK_ID:
        doc_type = "사례집"

    return {
        "doc_id": path.stem,
        "doc": f"{title}.pdf",
        "doc_type": doc_type,
        "split": split,
        "n_pages": len(pages),
        "pages": pages,
    }, images


def chunk_document(document, images, count, budget):
    pages = document["pages"]
    blocks = (
        page_blocks(pages, set(), set())
        if document["doc_type"] == "사례집"
        else law_blocks(pages, toc_pages(pages), images)
    )
    rows, emitted, first_by_article = [], [], {}

    for block in blocks:
        if (
            not joined(block.lines).strip()
            and block.kind != "toc"
            and block.page not in images
        ):
            continue

        art_no = None
        duplicate = None
        if block.number:
            number, suffix = block.number
            art_no = f"제{number}조" + (f"의{suffix}" if suffix else "")
            first_id = f"{document['doc_id']}#{len(rows) + 1:04d}"
            duplicate = first_by_article.get(block.number)
            first_by_article.setdefault(block.number, first_id)

        heading = search_heading(document["doc"], art_no, block.title)

        def count_indexed(text):
            return count(f"{heading}\n{text}")

        if count_indexed("") >= budget:
            raise ValueError(f"{document['doc_id']}: heading leaves no room for text")

        parts = pack_for_budget(block, count_indexed, budget)
        for lines in parts:
            first_page = lines[0].page if lines else block.page
            last_page = lines[-1].page if lines else block.page
            text = joined(lines)
            indexed_tokens = count_indexed(text)
            if indexed_tokens > budget:
                raise ValueError(f"{document['doc_id']}: chunk exceeds the token budget")

            row = {
                "chunk_id": f"{document['doc_id']}#{len(rows) + 1:04d}",
                **{key: document[key] for key in ("doc_id", "doc", "doc_type", "split")},
                "kind": "article_part" if block.kind == "article" and len(parts) > 1 else block.kind,
                "art_no": art_no,
                "art_title": block.title,
                "page_start": first_page,
                "page_end": last_page,
                "n_lines": len(lines),
                "text": text,
                "n_tokens": count(text),
                "n_chars": len(text),
            }
            if duplicate:
                row["dup_of"] = duplicate
            row["n_tokens_indexed"] = indexed_tokens
            row["has_image"] = any(first_page <= page <= last_page for page in images)

            rows.append(row)
            emitted.extend(lines)

    audit = verify_lines(pages, emitted, set(), rows)
    if not audit["ordered"] or audit["line_loss_or_change"] or audit["duplicate_or_overlap"]:
        raise ValueError(f"{document['doc_id']}: line preservation check failed")

    return rows, audit["source_lines"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=Path("docs/processed/pdfs"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/korag_chunks"))
    parser.add_argument("--budget", type=int, default=1200)
    parser.add_argument("--tokenizer-json", type=Path)
    args = parser.parse_args()

    if args.budget <= 0:
        parser.error("--budget must be positive")

    paths = sorted(
        args.pdf_dir.rglob("*.pdf"),
        key=lambda path: (path.parent.name, path.stem),
    )
    if not paths:
        parser.error(f"No PDFs found under {args.pdf_dir}")
    if len({path.stem for path in paths}) != len(paths):
        parser.error("Duplicate document IDs")

    cache = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507"
    count = token_counter(args.tokenizer_json or next(cache.rglob("tokenizer.json"), None))
    chunks = []
    source_lines = 0

    for path in paths:
        document, images = read_pdf(path)
        rows, lines = chunk_document(document, images, count, args.budget)
        chunks.extend(rows)
        source_lines += lines

    report = {
        "input": "pdf_text_extraction",
        "documents": len(paths),
        "budget": args.budget,
        "chunks": len(chunks),
        "chunks_by_split": dict(Counter(row["split"] for row in chunks)),
        "max_indexed_tokens": max(row["n_tokens_indexed"] for row in chunks),
        "line_loss": 0,
        "overlap": 0,
        "source_lines": source_lines,
    }

    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        for split in ("train", "val"):
            write_jsonl(
                stage / f"chunks_{split}.jsonl",
                [row for row in chunks if row["split"] == split],
            )
        (stage / "validation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for path in stage.iterdir():
            path.replace(args.out / path.name)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
