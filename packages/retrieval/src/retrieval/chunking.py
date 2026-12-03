"""KoRAG 법령은 항 단위, 사례집은 실제 문단 단위로 청킹한다.

법령: 항 하나 = 청크 하나 (항이 없는 조는 조 통째, 조각 상한을 넘는 항은 호 단위로). 항 조각마다 조 머리말 '제N조(제목)'을 붙인다.
      개정 표시 · 장 제목 · 삭제 조문은 지우고, 목차는 근거로 쓰는 질문이 있어 점선만 지운 작은 청크로 남긴다.
사례집: 질의요지 · 이유는 PDF 들여쓰기로 찾은 실제 문단 하나 = 청크 하나 (짧은 문단은 다음 문단에 붙이고, 긴 문단은 문장으로 나눈다).
        회답과 관계법령은 사례마다 한 청크 (청크 상한을 넘을 때만 나눈다. 관계법령은 법령 · 부칙 경계에서 먼저,
        그래도 넘으면 조문 · 별표 경계에서 나누고, 청크에 든 법령명 · 조문을 description 필드에 남긴다).
        관계법령은 법령명 줄 다음 줄이 제목 괄호가 붙은 조문이나 별표 · 별지일 때만 시작으로 본다.
        연혁 표시가 붙은 법령명 · 부칙 제목('구 「…」(… 시행된 것)')은 두 줄에 걸쳐도 제목으로 본다.
        각주 줄(쪽 아래 구분선 밑 작은 글씨. 번호 없는 둘째 줄 포함)과 본문에 남은 각주 번호는 지운다.
같은 조 · 같은 사례의 조각은 group 이 같다 (검색 후 합치기 · 회답 붙이기에 쓴다).
이미지 OCR 은 기본으로 끈다 (기존 ocr_chunks_*.jsonl 을 덮어쓰지 않는다). --ocr-images 로 다시 만들 수 있다.
"""

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha1, sha256
from itertools import groupby, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable

from common.io import artifacts_dir


MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
OCR_DPI = 300

LAW_HEADER = re.compile(r"법제처\s+\d+\s+국가법령정보센터")
CASEBOOK_ID = "d_c11bcef7"
CASEBOOK_TITLE = "2023 상반기 법령해석 사례집(상)"
MANIFEST_NAME = "law_doc_manifest.jsonl"
# --manifest 를 주지 않으면 --pdf-dir 위 폴더, 그다음 데이터 파트가 문서 목록을 두는 곳(artifacts/processed)에서 찾는다.
# 데이터 파트(korag.py)처럼 ARTIFACTS_DIR 을 따른다. 따르지 않으면 Colab 처럼 ARTIFACTS_DIR 을 바꾼 곳에서 문서 목록을 못 찾는다.
DEFAULT_MANIFESTS = (artifacts_dir("processed", MANIFEST_NAME),)
# 새 매니페스트의 split 은 프로젝트 문서 단위 나눔(train · dev · val), 이전 매니페스트의 split_origin 은 KoRAG 원본 나눔(train · val).
# 앞쪽 키가 있으면 그 값을 쓴다. 두 값은 뜻이 달라 dev 문서는 split=dev, split_origin=train 처럼 다를 수 있다.
MANIFEST_SPLIT_KEYS = ("split", "split_origin")
SPLITS = ("train", "dev", "val")  # 매니페스트 · 폴더에서 받는 split 값
# 청크 파일은 train · val 두 개다. dev 문서(KoRAG train 에서 뗀 문서)의 청크는 chunks_train.jsonl 에 쓰고, 청크의 split 값은 dev 로 둔다.
CHUNK_FILE_SPLITS = {"train": ("train", "dev"), "val": ("val",)}
CASE_START = re.compile(r"^질\s*의\s*제\s*목(?:\s*[0-9]+)?\s*$")
CASE_ID_LINE = re.compile(r"^\s*▶\s*안\s*건\s*번\s*호\s*(.*)$")
CASE_ID = re.compile(r"(?<![0-9])[0-9]{2}-[0-9]{4}(?![0-9])")
CASE_SECTION = re.compile(r"^[1-3]\.\s*(?:질\s*의\s*요\s*지|회\s*답|이\s*유)\s*$")

ARTICLE = re.compile(r"^제(\d+)조(?:의(\d+))?\s*([([])")
ARTICLE_NUMBER = re.compile(r"^제(\d+)조(?:의(\d+))?")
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

PART_LIMIT = 350  # 항 · 문단 조각 최대 토큰 (검색 머리말 제외)
MIN_PARAGRAPH_TOKENS = 60  # 이보다 짧은 사례집 문단은 다음 문단에 붙인다

AMENDMENT = re.compile(
    r"<(?:개정|신설|전문개정|타법개정|제목개정|본조신설|시행일)[^>]*>"
    r"|\[(?:본조신설|전문개정|제목개정|종전|시행일|본조제목개정)[^\]]*\]"
)
TOC_DOTS = re.compile(r"·{2,}\s*\d*")
SENTENCE_BREAK = re.compile(r"(?:[다요까]\.|\?)[\"'”’」』)]*\s*$")
FOOTNOTE = re.compile(r"^\s*(\d{1,4})\)\s")
FOOTNOTE_MAX_SIZE = 9.5  # 사례집 각주 글씨는 8.5pt, 본문은 10.8pt
CHAPTER_DIVIDER = re.compile(r"^\s*\d{1,2}\s*$")
# 가운뎃점은 PDF 마다 다른 문자가 쓰인다 (· ㆍ ･ ‧ ∙ ・): '건축물의 피난･방화구조 등의 기준에 관한 규칙'
LAW_NAME = re.compile(r"^\s*[가-힣A-Za-z0-9 ·ㆍ･‧∙・「」()]+(?:법|법률|령|규칙|규정)(?:\s*시행령|\s*시행규칙)?\s*$")
# 관계법령 안의 부칙 제목 줄: '부 칙', '법률 제10147호 지방공무원법 일부개정법률 부칙', '(… 일부개정된 것) 부칙 <제21139호, …>'
SUPPLEMENTARY = re.compile(r"부\s*칙\s*(?:<[^>]*>\s*)*$")
SAME_LAW_TAIL = re.compile(r"(?:^|\s)(?:같은|이)\s+(?:법|영|규칙)(?:\s*시행령|\s*시행규칙)?\s*$")
ARTICLE_REFERENCE = re.compile(r"제\d+조")
# 연혁 표시가 붙은 관계법령 법령명 · 부칙 제목. 한 줄이거나 두 줄에 걸친다:
# '구 「측량･수로조사 및 지적에 관한 법률」(2009. 6. 9. 법률 제9774호로 제정되어 2009.' ↵ '12. 10. 시행된 것)',
# '2011. 5. 30. 법률 제10756호로 일부개정된 「건축사법」', '대통령령 제31328호 건설산업기본법 시행령(… 개정된 것) 부칙'
HISTORY_START = re.compile(r"^(?:구\s|(?:법률|대통령령|총리령|[가-힣]+부령)\s*제\d+호|\d{4}\.\s*\d{1,2}\.\s*\d{1,2}\.)")
HISTORY_NOTE = re.compile(r"제\d+호")
HISTORY_END = re.compile(r"(?:것\)|」|부\s*칙)\s*(?:<[^>]*>\s*)*$")
# 관계법령의 별표 제목이 '[별표' 로 시작하지 않는 줄: '■ 환경영향평가법 시행령 [별표 3]', '여객자동차 운수사업법 시행령 [별표 1의3]'
BOXED_APPENDIX = re.compile(r"^■\s*(?P<law>[^\[]*?)\s*(?P<label>\[(?:별표|별지)[^\]]*\])")
LAW_APPENDIX = re.compile(
    r"^(?P<law>[가-힣A-Za-z0-9 ·ㆍ･‧∙・「」()]+(?:법|법률|령|규칙|규정)(?:\s*시행령|\s*시행규칙)?)\s*"
    r"(?P<label>\[(?:별표|별지)[^\]]*\])\s*(?:<[^>]*>\s*)*$"
)
RELATED_LABEL = re.compile(r"^\s*(\[별표\s*[\d의]*\]|\[별지[^\]]*\]|제\d+조(?:의\d+)?)")
CASE_SECTION_NAMES = {"1": "질의요지", "2": "회답", "3": "이유"}


@dataclass(frozen=True)
class Line:
    page: int
    index: int
    text: str
    offset: int = 0
    paragraph_start: bool = False
    footnote: bool = False  # 사례집 각주 영역(쪽 아래 구분선 밑 작은 글씨)의 줄. 번호 없는 각주 둘째 줄도 포함


@dataclass
class Block:
    kind: str
    lines: list[Line] = field(default_factory=list)
    number: tuple[int, int] | None = None
    title: str | None = None
    page: int | None = None
    case_ids: list[str] = field(default_factory=list)


def article_heading(text: str) -> tuple[tuple[int, int], str, str] | None:
    text = text.lstrip()
    if DELETED.match(text):
        number = ARTICLE_NUMBER.match(text)
        return (int(number[1]), int(number[2] or 0)), "삭제", ""

    match = ARTICLE.match(text)
    if match is None:
        return None

    number = (int(match[1]), int(match[2] or 0))
    opening = match[3]
    closing = ")" if opening == "(" else "]"
    depth = 1
    for i in range(match.end(), len(text)):
        if text[i] == opening:
            depth += 1
        elif text[i] == closing:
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
        starts = page.get("paragraph_starts", ())
        footnotes = page.get("footnote_lines", ())
        lines = [
            Line(number, i, text, paragraph_start=i in starts, footnote=i in footnotes)
            for i, text in enumerate(page["text_clean"].splitlines())
        ]
        if any(line.text.strip() for line in lines) or number in image_pages or number in toc:
            blocks.append(Block("toc" if number in toc else "page", lines, page=number))
    return blocks


def case_blocks(pages: list[dict]) -> list[Block]:
    blocks = []
    current: Block | None = None
    for page in page_blocks(pages, set(), set()):
        front_matter = Block("page", page=page.page)
        for line in page.lines:
            if CASE_START.fullmatch(line.text.strip()):
                current = Block("case", page=line.page)
                blocks.append(current)
            if current is None:
                if not front_matter.lines:
                    blocks.append(front_matter)
                front_matter.lines.append(line)
            else:
                current.lines.append(line)

    for block in blocks:
        if block.kind != "case":
            continue
        for index, line in enumerate(block.lines[1:], start=1):
            if CASE_SECTION.fullmatch(line.text.strip()):
                break
            if match := CASE_ID_LINE.match(line.text):
                if block.title is None:
                    block.title = " ".join(
                        title_line.text.strip()
                        for title_line in block.lines[1:index]
                        if title_line.text.strip()
                    )
                block.case_ids.extend(CASE_ID.findall(match[1]))
        if not block.case_ids:
            raise ValueError(f"PDF {block.page}쪽 질의제목의 안건번호를 찾지 못했습니다.")

    if not any(block.kind == "case" for block in blocks):
        raise ValueError("사례집에서 질의제목을 찾지 못했습니다.")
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

    # 장 제목만 있는 블록은 다음 내용 앞에 붙여 원문 순서를 보존한다.
    merged = []
    chapter_lines = []
    for block in blocks:
        if block.kind == "chapter" and all(
            not line.text.strip() or CHAPTER.match(line.text.lstrip())
            for line in block.lines
        ):
            chapter_lines.extend(block.lines)
            continue
        if chapter_lines:
            block.lines[:0] = chapter_lines
            chapter_lines = []
        merged.append(block)
    if chapter_lines:
        if merged:
            merged[-1].lines.extend(chapter_lines)
        else:
            merged.append(Block("chapter", chapter_lines))
    return merged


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
    elif block.kind == "case":
        markers = (CASE_SECTION,)
    elif block.kind in {"page", "toc"} and any(TOC_LEADER.search(line.text) for line in block.lines):
        markers = (ITEM,)
    return split_units(block.lines, count, limit, markers, casebook=block.kind == "case")


def split_units(
    lines: list[Line],
    count: TokenCount,
    limit: int,
    markers: tuple[re.Pattern, ...],
    *,
    casebook: bool = False,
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
            for part in split_units(group, count, limit, tuple(remaining), casebook=casebook)
        ]

    for line in lines:
        if groups[-1]:
            previous = groups[-1][-1].text
            sentence_end = SENTENCE_END.search(previous)
            case_boundary = casebook and (
                line.paragraph_start or previous.rstrip().endswith(("?", "!"))
            )
            if sentence_end or case_boundary:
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
    removed: list[Line],
    chunks: list[dict],
) -> dict:
    """원문의 빈 줄이 아닌 줄이 모두 청크에 한 번씩 순서대로 들어갔거나, 이유를 남기고 일부러 지웠는지 확인한다."""
    removed_keys = {(line.page, line.index) for line in removed}
    expected = {
        (page["page"], index): text
        for page in pages
        for index, text in enumerate(page["text_clean"].splitlines())
        if text.strip() and (page["page"], index) not in removed_keys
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
        if key in removed_keys:
            duplicate_or_overlap += 1  # 지운 줄이 청크에도 들어가면 안 된다
            continue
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
        "removed_lines": len(removed_keys),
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


def normalize_spaces(text: str) -> str:
    """줄바꿈을 유지하면서 연속된 가로 공백을 한 칸으로 줄인다."""
    return re.sub(r"[ \t\u00a0]{2,}", " ", text)


def footnote_rule_top(page) -> float | None:
    """사례집 각주 구분선(왼쪽 여백에서 시작하는 짧은 가로선)의 y. 없으면 None."""
    width = page.rect.width
    tops = [
        rect.y0
        for rect in (drawing["rect"] for drawing in page.get_drawings())
        if abs(rect.x0 / width - 0.138) < 0.01 and 0.2 < rect.width / width < 0.3 and rect.height < 2
    ]
    return min(tops, default=None)


def read_casebook_page(page) -> tuple[list[str], set[int], set[int], int]:
    import pymupdf

    lines, paragraph_starts, footnote_lines = [], set(), set()
    removed = 0
    width, height = page.rect.width, page.rect.height
    # 각주는 구분선 밑에 작은 글씨(8.5pt, 본문 10.8pt)로 온다. 번호 '352)' 로 시작하는 첫 줄만이 아니라
    # 번호 없는 둘째 줄('참조' 등)까지 각주로 표시해 본문에 남지 않게 한다.
    rule_top = footnote_rule_top(page)
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", ()):
            x, top, _, bottom = line["bbox"]
            text = normalize_spaces("".join(span["text"] for span in line["spans"]))
            content = text.strip()
            if rule_top is not None and top > rule_top and content and max(span["size"] for span in line["spans"]) < FOOTNOTE_MAX_SIZE:
                footnote_lines.add(len(lines))
            header = top < height * 0.095 and (
                content == "2023 법령해석 사례집(상)" or CHAPTER.match(content)
            )
            footer = top > height * 0.90 and content == str(page.number - 7)
            if header or footer:
                removed += 1
                continue
            # 이 사례집의 본문 문단 들여쓰기는 페이지 폭의 약 16% 위치에 온다.
            if width * 0.151 <= x <= width * 0.166 and height * 0.10 < bottom < height * 0.87:
                paragraph_starts.add(len(lines))
            lines.append(text)
    return lines, paragraph_starts, footnote_lines, removed


def read_pdf(
    path: Path, doc_id: str | None = None, doc: str | None = None, split: str | None = None
) -> tuple[dict, set[int]]:
    """PDF 를 읽는다. doc(파일명) · split 을 주지 않으면 파일 경로에서 정한다. 매니페스트 값을 넘기면 파일을 옮기거나 이름을 바꿔도 같다."""
    import pymupdf

    doc_id = doc_id or path.stem
    doc = doc or path.name
    pages, images = [], set()
    title = CASEBOOK_TITLE if doc_id == CASEBOOK_ID else ""
    split = split or path.parent.name
    if split not in SPLITS:
        raise ValueError(f"{path}: split 을 알 수 없습니다({split}). train/ · dev/ · val/ 폴더에 두거나 매니페스트의 split(이전 형식은 split_origin) 을 쓴다")

    with pymupdf.open(path) as pdf:
        for page in pdf:
            number = page.number + 1
            starts, footnotes, removed = set(), set(), 0
            if doc_id == CASEBOOK_ID:
                lines, starts, footnotes, removed = read_casebook_page(page)
            else:
                lines = [normalize_spaces(line) for line in page.get_text("text").splitlines()]

            if doc_id != CASEBOOK_ID and len(lines) > 1 and LAW_HEADER.fullmatch(lines[0].strip()):
                title = title or lines[1].strip()
                lines = lines[2:]

            pages.append({
                "page": number, "text_clean": "\n".join(lines),
                "paragraph_starts": starts, "footnote_lines": footnotes, "removed_margin_lines": removed,
            })
            if page.get_image_info():
                images.add(number)

        title = title or pdf.metadata.get("title") or Path(doc).stem

    doc_type = next(
        (kind for kind in ("시행규칙", "시행령", "규칙", "법률") if title.endswith(kind)),
        "법령",
    )
    if doc_id == CASEBOOK_ID:
        doc_type = "사례집"

    return {
        "doc_id": doc_id,
        "doc": doc,
        "doc_type": doc_type,
        "split": split,
        "n_pages": len(pages),
        "pages": pages,
    }, images


def clean_text(text: str) -> str:
    """개정 표시를 지우고 가로 공백을 줄인 뒤 빈 줄을 뺀다."""
    lines = (normalize_spaces(line).rstrip() for line in AMENDMENT.sub("", text).split("\n"))
    return "\n".join(line for line in lines if line.strip())


def split_at(lines: list[Line], marker: re.Pattern) -> list[list[Line]]:
    """marker 로 시작하는 줄에서 새 묶음을 연다 (항 ①, 호 1. 등)."""
    groups: list[list[Line]] = [[]]
    for line in lines:
        if groups[-1] and marker.match(line.text.lstrip()):
            groups.append([])
        groups[-1].append(line)
    return [group for group in groups if group]


def sentence_groups(lines: list[Line]) -> list[list[Line]]:
    groups: list[list[Line]] = [[]]
    for line in lines:
        groups[-1].append(line)
        if SENTENCE_BREAK.search(line.text):
            groups.append([])
    return [group for group in groups if group]


def pack_groups(groups: list[list[Line]], count: TokenCount, limit: int, prefix: str = "", balance: bool = False) -> list[list[Line]]:
    """묶음을 이어 붙여 limit 이하 조각으로 나눈다. 한 묶음이 넘으면 줄 단위, 한 줄이 넘으면 줄 안에서 자른다.

    balance=True 이면(사례집 문단에만 쓴다): 앞에서부터 꽉 채우면 마지막에 한 줄짜리 꼬리가 남을 수 있어
    (예: 사례 23-0145 의 361토큰 문단 → 332 + 29), 먼저 limit 으로 필요한 조각 수를 세고,
    같은 조각 수가 나오는 가장 작은 예산으로 다시 나눠 크기를 고르게 한다.
    법령 · 목차 등에 켜면 dev 측정이 조금 내려가(2026-12-02) 끄고 둔다.
    묶음 · 줄을 통째로 둘지는 limit 으로 정하므로 자르는 자리 규칙은 그대로이고, 어느 조각도 limit 을 넘지 않는다.
    """

    def size(lines):
        return count(prefix + clean_text(joined(lines)))

    def pack(budget: int) -> list[list[Line]]:
        parts: list[list[Line]] = []
        current: list[Line] = []
        for group in groups:
            if size(group) <= limit:
                if current and size(current + group) > budget:
                    parts.append(current)
                    current = []
                current = current + group
                continue
            if current:
                parts.append(current)
                current = []
            for line in group:
                if size([line]) > limit:
                    if current:
                        parts.append(current)
                        current = []
                    parts.extend([piece] for piece in split_long_line(line, lambda text: count(prefix + text), limit))
                    continue
                if current and size(current + [line]) > budget:
                    parts.append(current)
                    current = []
                current.append(line)
            if current:
                parts.append(current)
                current = []
        if current:
            parts.append(current)
        return parts

    parts = pack(limit)
    if not balance or len(parts) < 2:
        return parts
    low, high = 1, limit  # 조각 수가 len(parts) 를 넘지 않는 가장 작은 예산을 찾는다
    while low < high:
        middle = (low + high) // 2
        if len(pack(middle)) <= len(parts):
            high = middle
        else:
            low = middle + 1
    balanced = pack(low)
    return balanced if len(balanced) == len(parts) else parts


def strip_footnote_marks(text: str, numbers: set[str]) -> str:
    """본문에 남은 이 사례의 각주 번호를 지운다 ('감리업자221)는' → '감리업자는'). '가목1)' 같은 목 · 호 번호는 남긴다."""
    if not numbers:
        return text
    alternatives = "|".join(sorted(numbers, key=len, reverse=True))
    return re.sub(rf"(?<=[^\d\s목호])(?:{alternatives})\)(?!\d)", "", text)


class ChunkWriter:
    """청크 행을 만들고, 원문 줄이 청크에 들어갔는지(emitted) 일부러 지웠는지(removed)를 기록한다."""

    def __init__(self, document: dict, images: set[int], count: TokenCount, budget: int, part_limit: int) -> None:
        self.document = document
        self.images = images
        self.count = count
        self.budget = budget
        self.part_limit = part_limit
        self.rows: list[dict] = []
        self.emitted: list[Line] = []
        self.removed: list[Line] = []
        self.removed_by_reason: Counter = Counter()

    def next_id(self) -> str:
        return f"{self.document['doc_id']}#{len(self.rows) + 1:04d}"

    def remove(self, reason: str, lines: list[Line]) -> None:
        lines = [line for line in lines if line.text.strip()]
        self.removed.extend(lines)
        self.removed_by_reason[reason] += len(lines)

    def add(self, kind: str, lines: list[Line], text: str, heading: str, **fields) -> None:
        text = text.strip()
        if not lines:
            return
        if not text:
            self.remove("empty_after_cleaning", lines)
            return
        indexed_tokens = self.count(f"{heading}\n{text}")
        if indexed_tokens > self.budget:
            raise ValueError(f"{self.document['doc_id']}: chunk exceeds the token budget ({indexed_tokens} > {self.budget})")
        pages = sorted({line.page for line in lines})
        self.rows.append({
            "chunk_id": self.next_id(),
            **{key: self.document[key] for key in ("doc_id", "doc", "doc_type", "split")},
            "kind": kind,
            "group": None,
            "art_no": None,
            "art_title": None,
            **fields,
            "page_start": pages[0],
            "page_end": pages[-1],
            "pages": pages,
            "n_lines": len(lines),
            "text": text,
            "n_tokens": self.count(text),
            "n_chars": len(text),
            "search_heading": heading,
            "n_tokens_indexed": indexed_tokens,
            "has_image": any(page in self.images for page in pages),
        })
        # 모든 청크가 같은 칸을 갖게 한다(나중에 설명을 채울 자리). 관계법령처럼 값이 있으면 그대로 둔다.
        self.rows[-1].setdefault("description", "")
        self.emitted.extend(lines)

    def add_plain(self, kind: str, lines: list[Line], heading: str) -> None:
        """조 · 사례가 아닌 본문(앞쪽 쪽, 별표, 부칙 등): 목차 점선 줄은 지우고 문장 단위로 조각 상한까지 묶는다."""
        leaders = [line for line in lines if TOC_LEADER.search(line.text)]
        self.remove("toc_leader", leaders)
        rest = [line for line in lines if not TOC_LEADER.search(line.text)]
        for part in pack_groups(sentence_groups(rest), self.count, self.part_limit):
            self.add(kind, part, clean_text(joined(part)), heading)


def law_chunks(document: dict, blocks: list[Block], writer: ChunkWriter) -> None:
    count, limit, doc = writer.count, writer.part_limit, document["doc"]
    first_by_article: dict[tuple[int, int], str] = {}
    for block_index, block in enumerate(blocks):
        lines = [line for line in block.lines if line.text.strip()]
        if not lines:
            continue

        if block.kind == "toc":
            # 목차 쪽을 근거로 한 질문이 있어 목차도 작은 청크로 남긴다. 점선과 쪽 번호만 지운다.
            for part in pack_groups([[line] for line in lines], count, limit, "[목차] "):
                text = "[목차] " + clean_text(TOC_DOTS.sub("", joined(part)))
                writer.add("toc", part, text, search_heading(doc))
            continue

        writer.remove("chapter_heading", [line for line in lines if CHAPTER.match(line.text.lstrip())])
        body_lines = [line for line in lines if not CHAPTER.match(line.text.lstrip())]
        if not body_lines:
            continue
        body = clean_text(joined(body_lines)).lstrip()
        if not body:
            writer.remove("amendment_only", body_lines)
            continue
        if DELETED.match(body):
            writer.remove("deleted_article", body_lines)
            continue

        if block.kind != "article":
            writer.add_plain(block.kind, body_lines, search_heading(doc))
            continue

        number, suffix = block.number
        art_no = f"제{number}조" + (f"의{suffix}" if suffix else "")
        fields = {"group": f"{document['doc_id']}|{art_no}|{block_index}", "art_no": art_no, "art_title": block.title}
        if duplicate := first_by_article.get(block.number):
            fields["dup_of"] = duplicate
        first_by_article.setdefault(block.number, writer.next_id())

        head = f"{art_no}({block.title}) " if block.title else f"{art_no} "
        heading = search_heading(doc, art_no, block.title)
        paragraphs = split_at(body_lines, PARAGRAPH)
        # 조 제목만 있는 줄 다음 줄에서 ①이 시작하면 제목 줄을 첫 항에 붙인다.
        if len(paragraphs) > 1 and len(paragraphs[0]) == 1 and (title := article_heading(paragraphs[0][0].text)) and not title[2]:
            paragraphs[:2] = [paragraphs[0] + paragraphs[1]]
        for paragraph in paragraphs:
            if count(head + clean_text(joined(paragraph))) <= limit:
                parts = [paragraph]
            else:
                parts = pack_groups(split_at(paragraph, ITEM), count, limit, head)
            for part in parts:
                text = clean_text(joined(part))
                if not (part[0].offset == 0 and article_heading(part[0].text)):
                    text = head + text
                writer.add("hang", part, text, heading, **fields)


def split_case(block: Block, writer: ChunkWriter) -> tuple[dict[str, list[Line]], set[str]]:
    """사례 블록을 질의요지 · 회답 · 이유 · 관계법령 줄로 나누고, 머리말 · 장 구분 잡음 · 각주 줄은 지운다."""
    sections: dict[str, list[Line]] = {name: [] for name in ("질의요지", "회답", "이유", "관계법령")}
    section = None
    footnote_numbers = set()
    texts = [line.text for line in block.lines]
    for index, line in enumerate(block.lines):
        text = line.text
        if not text.strip():
            continue
        # 각주 영역의 줄은 사례의 어느 부분에 끼어 있든 지운다 (번호 없는 둘째 줄 포함). 번호는 본문 각주 표시를 지우는 데 쓴다.
        # 구분선이 없는 쪽을 대비해, 관계법령 밖에서 '번호)' 로 시작하는 줄도 예전처럼 각주로 본다.
        footnote = FOOTNOTE.match(text)
        if line.footnote or (section is not None and section != "관계법령" and footnote):
            if footnote:
                footnote_numbers.add(footnote[1])
            writer.remove("footnote", [line])
            continue
        if CASE_SECTION.fullmatch(text.strip()):
            section = CASE_SECTION_NAMES[text.strip()[0]]
            writer.remove("case_section_heading", [line])
            continue
        if section is None:
            # 질의제목 · 제목 · 안건번호 줄. 안건번호와 제목은 청크 머리말과 search_heading 에 남는다.
            writer.remove("case_title", [line])
            continue
        if CHAPTER.match(text.lstrip()) or CHAPTER_DIVIDER.fullmatch(text) or "｜" in text:
            writer.remove("chapter_divider", [line])
            continue
        if section == "이유" and law_heading(texts, index):
            section = "관계법령"
        sections[section].append(line)
    return sections, footnote_numbers


def case_paragraphs(lines: list[Line], count: TokenCount) -> list[list[Line]]:
    """들여쓰기로 찾은 문단으로 나누고, 짧은 문단은 다음 문단에 붙인다 (마지막에 남으면 앞 문단에)."""
    paragraphs: list[list[Line]] = []
    for line in lines:
        if not paragraphs or line.paragraph_start:
            paragraphs.append([])
        paragraphs[-1].append(line)

    merged: list[list[Line]] = []
    buffer: list[Line] = []
    for paragraph in paragraphs:
        buffer = buffer + paragraph
        if count(clean_text(joined(buffer))) >= MIN_PARAGRAPH_TOKENS:
            merged.append(buffer)
            buffer = []
    if buffer:
        if merged:
            merged[-1] = merged[-1] + buffer
        else:
            merged.append(buffer)
    return merged


def appendix_heading(text: str) -> re.Match | None:
    """'[별표' 로 시작하지 않는 별표 제목 줄 ('■ … [별표 3]', '법령명 [별표 1의3]'). law · label 그룹을 가진다."""
    text = text.strip()
    return BOXED_APPENDIX.match(text) or LAW_APPENDIX.match(text)


def related_article_start(text: str) -> bool:
    """관계법령에서 새 조문 · 별표가 시작하는 줄: 제목 괄호가 붙은 조문(제5조(시험의 일부면제)) 이나 별표 · 별지 제목.
    '제33조, 제43조제1항, …' 처럼 줄바꿈으로 조 번호가 줄 앞에 온 본문 줄은 새 조문으로 보지 않는다."""
    text = text.lstrip()
    return bool(ARTICLE.match(text) or APPENDIX.match(text) or appendix_heading(text))


def related_law_name(text: str, next_text: str) -> bool:
    """관계법령의 법령명 줄: 법령명만 있는 줄이고 다음 줄에서 조문 · 별표가 시작한다.
    이유 본문에서 '… 같은 법' 으로 끝나고 다음 줄이 '제11조를 …' 로 이어지는 줄을 법령명으로 보지 않는다."""
    return (
        bool(LAW_NAME.match(text))
        and not SAME_LAW_TAIL.search(text)
        and not ARTICLE_REFERENCE.search(text)
        and related_article_start(next_text)
    )


def heading_text(texts: list[str]) -> str:
    """제목 줄을 한 줄로 잇는다. PDF 줄바꿈으로 갈라진 '제15510' ↵ '호로' 는 붙인다."""
    return re.sub(r"(제\d+)\s+호", r"\1호", " ".join(text.strip() for text in texts))


def law_heading(texts: list[str], index: int) -> int:
    """index 줄에서 관계법령 법령명 제목이 시작하면 제목 줄 수(1 · 2)를, 아니면 0 을 돌려준다.
    제목 다음 줄에서 조문 · 별표가 시작해야 한다. 연혁 표시가 붙은 제목은 두 줄에 걸칠 수 있다.
    '구 「지적법」(… 이하 같음) 제26조' 처럼 조 번호가 든 이유 본문 줄은 제목으로 보지 않는다."""

    def at(position: int) -> str:
        return texts[position] if position < len(texts) else ""

    if related_law_name(at(index), at(index + 1)):
        return 1
    for size in (1, 2):
        if index + size > len(texts):
            break
        text = heading_text(texts[index : index + size])
        if (
            HISTORY_START.match(text)
            and HISTORY_NOTE.search(text)
            and HISTORY_END.search(text)
            and not ARTICLE_REFERENCE.search(text)
            and related_article_start(at(index + size))
        ):
            return size
    return 0


def related_articles(lines: list[Line]) -> list[dict]:
    """관계법령 줄을 조문 · 별표 단위로 나눈다. 조문마다 law(법령명, 부칙이면 '… 부칙'), label(조 · 별표 이름), lines,
    section_start(법령명 줄 · 부칙 줄로 시작하면 True) 를 가진다. 법령명 줄과 부칙 줄은 지우지 않고 그 조문 줄들 앞에 둔다.
    연혁 표시가 붙은 제목은 제목 줄 전체를 법령명으로 쓴다 (현행 법령과 이전 법령을 구분한다)."""
    articles: list[dict] = []
    law, section_law, header = None, None, []
    texts = [line.text for line in lines]
    rest = 0  # 두 줄 제목의 남은 줄 수
    for index, line in enumerate(lines):
        if rest:
            rest -= 1
            header.append(line)
            continue
        if size := law_heading(texts, index):
            law = section_law = heading_text(texts[index : index + size])
            header.append(line)
            rest = size - 1
            continue
        next_line = texts[index + 1] if index + 1 < len(texts) else ""
        if SUPPLEMENTARY.search(line.text.strip()) and related_article_start(next_line):
            if law and SUPPLEMENTARY.search(law):
                section_law = law
            else:
                section_law = f"{law} 부칙" if law else "부칙"
            header.append(line)
            continue
        if related_article_start(line.text) or not articles:
            if appendix := appendix_heading(line.text):
                # 별표 제목 줄에 법령명이 있으면 그 법령명을 쓴다 ('■ [별표 1의2]' 처럼 없으면 앞 법령명).
                article_law, label = appendix["law"].strip() or section_law, appendix["label"]
            else:
                match = RELATED_LABEL.match(line.text)
                article_law, label = section_law, match[1] if match else ""
            articles.append({"law": article_law, "label": label, "lines": header, "section_start": bool(header)})
            header = []
        articles[-1]["lines"].append(line)
    return articles


def related_chunks(articles: list[dict], count: TokenCount, limit: int, head: str) -> list[tuple[list[Line], str, str]]:
    """사례 하나의 관계법령을 한 청크로 묶는다. (줄들, 머리말, 설명) 목록을 돌려준다.
    상한을 넘으면 법령명 줄 · 부칙 줄 경계에서 먼저 나누고, 법령(부칙) 하나가 상한을 넘을 때만 조문 · 별표 경계에서 나눈다.
    조문 · 별표 하나가 상한을 넘을 때만 그 안을 항(없으면 줄) 경계에서 나눈다.
    이어지는 청크가 법령명 줄 없이 시작하면 머리말에 법령명을 붙인다. 설명은 청크에 든 법령명과 조 · 별표 이름이다."""

    def prefix_for(first: dict) -> str:
        return " ".join(x for x in (head, None if first["section_start"] else first["law"]) if x) + "\n"

    def lines_of(group: list[dict]) -> list[Line]:
        return [line for article in group for line in article["lines"]]

    def size(group: list[dict]) -> int:
        return count(prefix_for(group[0]) + clean_text(joined(lines_of(group))))

    def describe(group: list[dict], suffix: str = "") -> str:
        laws: dict[str, list[str]] = {}
        for article in group:
            laws.setdefault(article["law"] or "", []).append(article["label"])
        parts = (" ".join(x for x in (law, ", ".join(label for label in labels if label)) if x) for law, labels in laws.items())
        return " / ".join(part for part in parts if part) + suffix

    sections: list[list[dict]] = []
    for article in articles:
        if article["section_start"] or not sections:
            sections.append([])
        sections[-1].append(article)

    chunks: list[tuple[list[Line], str, str]] = []
    current: list[dict] = []

    def flush() -> None:
        if current:
            chunks.append((lines_of(current), prefix_for(current[0]), describe(current)))
            current.clear()

    def add_unit(unit: list[dict], too_big: Callable[[list[dict]], None]) -> None:
        if current and size(current + unit) <= limit:
            current.extend(unit)
            return
        flush()
        if size(unit) <= limit:
            current.extend(unit)
            return
        too_big(unit)

    def split_article(unit: list[dict]) -> None:
        article = unit[0]
        prefix = " ".join(x for x in (head, article["law"], article["label"]) if x) + "\n"
        parts = pack_groups(split_at(article["lines"], PARAGRAPH), count, limit, prefix)
        for number, part in enumerate(parts, start=1):
            chunks.append((part, prefix, describe(unit, f" ({number}/{len(parts)})")))

    def split_section(unit: list[dict]) -> None:
        for article in unit:
            add_unit([article], split_article)
        flush()  # 나눈 법령(부칙)의 남은 조문을 다음 법령과 섞지 않는다

    for section in sections:
        add_unit(section, split_section)
    flush()
    return chunks


def casebook_chunks(document: dict, blocks: list[Block], writer: ChunkWriter) -> None:
    count, limit, doc = writer.count, writer.part_limit, document["doc"]
    for block in blocks:
        lines = [line for line in block.lines if line.text.strip()]
        if not lines:
            continue
        if block.kind != "case":
            writer.add_plain("page", lines, search_heading(doc))
            continue

        ids = ", ".join(block.case_ids)
        heading = search_heading(doc, ids, block.title)
        fields = {
            "group": f"{document['doc_id']}|{','.join(block.case_ids)}",
            "case_ids": block.case_ids.copy(),
            "case_title": block.title,
        }
        sections, footnote_numbers = split_case(block, writer)
        if not any(sections.values()):
            raise ValueError(f"PDF {block.page}쪽 사례에서 질의요지 · 회답 · 이유를 찾지 못했습니다.")

        def add(kind, part, prefix, **extra):
            text = strip_footnote_marks(prefix + clean_text(joined(part)), footnote_numbers)
            writer.add(kind, part, text, heading, **fields, **extra)

        # 회답과 관계법령은 사례마다 한 청크가 원칙이다. 검색 머리말까지 청크 상한을 넘을 때만 나눈다.
        whole_limit = writer.budget - count(f"{heading}\n") - 1

        # 원문 순서(질의요지 → 회답 → 이유 → 관계법령)대로 내보낸다.
        for name in ("질의요지", "회답", "이유", "관계법령"):
            section_lines = sections[name]
            if not section_lines:
                continue
            if name == "회답":
                prefix = f"[안건 {ids} 회답]\n"
                for part in pack_groups(sentence_groups(section_lines), count, whole_limit, prefix):
                    add(name, part, prefix)
            elif name == "관계법령":
                # 사례 하나의 관계법령 = 청크 하나. 상한을 넘으면 법령 · 부칙 경계, 그다음 조문 · 별표 경계에서 나눈다.
                for part, prefix, description in related_chunks(related_articles(section_lines), count, whole_limit, f"[안건 {ids} 관계법령]"):
                    add(name, part, prefix, description=description)
            else:
                prefix = f"[안건 {ids} {name}]\n"
                for paragraph in case_paragraphs(section_lines, count):
                    if count(prefix + clean_text(joined(paragraph))) <= limit:
                        parts = [paragraph]
                    else:
                        parts = pack_groups(sentence_groups(paragraph), count, limit, prefix, balance=True)
                    for part in parts:
                        add(name, part, prefix)


def chunk_document(document, images, count, budget, part_limit=PART_LIMIT):
    pages = document["pages"]
    writer = ChunkWriter(document, images, count, budget, part_limit)
    if document["doc_type"] == "사례집":
        casebook_chunks(document, case_blocks(pages), writer)
    else:
        law_chunks(document, law_blocks(pages, toc_pages(pages), images), writer)

    audit = verify_lines(pages, writer.emitted, writer.removed, writer.rows)
    if not audit["ordered"] or audit["line_loss_or_change"] or audit["duplicate_or_overlap"]:
        raise ValueError(f"{document['doc_id']}: line preservation check failed: {audit}")

    return writer.rows, audit, writer.removed_by_reason


@dataclass(frozen=True)
class InputDocument:
    path: Path
    doc_id: str
    doc: str  # 청크의 doc (= 검색 결과 source). PDF 파일명
    split: str


def find_manifest(pdf_dir: Path, manifest: Path | None = None) -> Path | None:
    if manifest is not None:
        if not manifest.is_file():
            raise FileNotFoundError(f"매니페스트가 없습니다: {manifest}")
        return manifest
    return next((path for path in (pdf_dir.parent / MANIFEST_NAME, *DEFAULT_MANIFESTS) if path.is_file()), None)


def manifest_split(row: dict) -> str:
    """매니페스트 행의 split. 새 형식(2026-12-02 데이터 파트 law_doc_manifest.jsonl)은 프로젝트 나눔 split(train · dev · val),
    이전 형식은 KoRAG 원본 나눔 split_origin(train · val)이다. split 이 있으면 split 을 쓰고 split_origin 은 보지 않는다."""
    name = row.get("doc") or row.get("doc_id")
    key = next((key for key in MANIFEST_SPLIT_KEYS if row.get(key) is not None), None)
    if key is None:
        raise ValueError(f"매니페스트의 {name}: split(이전 형식은 split_origin) 이 없습니다")
    if row[key] not in SPLITS:
        raise ValueError(f"매니페스트의 {name}: {key}={row[key]!r} 는 {' · '.join(SPLITS)} 가 아닙니다")
    return row[key]


def rows_by_file(rows: list[dict]) -> dict[str, list[dict]]:
    """청크 파일 이름(train · val)별 행. split 이 dev 인 행은 train 파일에 넣는다."""
    return {name: [row for row in rows if row["split"] in splits] for name, splits in CHUNK_FILE_SPLITS.items()}


def input_documents(pdf_dir: Path, manifest: Path | None = None) -> list[InputDocument]:
    """--pdf-dir 아래(하위 폴더 포함) PDF 마다 doc_id · doc · split 을 정한다.
    매니페스트가 있으면 PDF 내용의 sha256 으로 매니페스트 행을 찾는다. PDF 폴더를 옮기거나 파일명을 바꿔도 doc_id · doc · split 이
    그대로여서 chunk_id 가 바뀌지 않는다. 매니페스트에 없는 PDF 가 있으면 멈춘다(조용히 다른 doc_id 를 만들지 않는다).
    매니페스트가 없으면 데이터 파트와 같은 규칙(d_ + 파일명 sha1 앞 8자리, 파일명이 d_xxxxxxxx 면 그대로)으로 정하고,
    split 은 상위 폴더 이름(train · dev · val)이다. 이때는 파일명을 바꾸면 doc_id 가 바뀐다."""
    paths = sorted(pdf_dir.rglob("*.pdf"))
    manifest = find_manifest(pdf_dir, manifest)
    if manifest is None:
        print(f"경고: {MANIFEST_NAME} 를 찾지 못해 파일명으로 doc_id 를 만듭니다 (--manifest 로 지정)", file=sys.stderr)
        return sorted(
            (
                InputDocument(
                    path,
                    path.stem if re.fullmatch(r"d_[0-9a-f]{8}", path.stem) else f"d_{sha1(path.name.encode('utf-8')).hexdigest()[:8]}",
                    path.name,
                    path.parent.name,
                )
                for path in paths
            ),
            key=lambda item: (item.split, item.doc_id),
        )

    with manifest.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    by_hash = {row["sha256"]: row for row in rows}
    documents, unknown = [], []
    for path in paths:
        row = by_hash.get(sha256(path.read_bytes()).hexdigest())
        if row is None:
            unknown.append(path.name)
            continue
        documents.append(InputDocument(path, row["doc_id"], row["doc"], manifest_split(row)))
    if unknown:
        raise ValueError(
            f"{manifest} 에 없는 PDF {len(unknown)}개(내용이 바뀌었거나 새 문서): {', '.join(unknown[:5])}. "
            "데이터 파트의 매니페스트를 새로 받거나 --manifest 로 맞는 파일을 지정한다"
        )
    missing = sorted({row["doc"] for row in rows} - {document.doc for document in documents})
    if missing:
        print(f"경고: 매니페스트의 문서 {len(missing)}개가 {pdf_dir} 에 없습니다: {', '.join(missing[:5])}", file=sys.stderr)
    print(f"매니페스트: {manifest} (PDF 내용 sha256 으로 문서 {len(documents)}개를 찾음)", file=sys.stderr)
    return sorted(documents, key=lambda item: (item.split, item.doc_id))


def ruling_lines(pixel_lines, threshold):
    """표의 가로선과 세로선이 여러 픽셀에 걸쳐 있으면 한 경계로 묶는다."""
    dark = bytes(1 if value < 145 else 0 for value in range(256))
    is_rule = (sum(line.translate(dark)) >= threshold for line in pixel_lines)
    return [[index for index, _ in run] for ruled, run in groupby(enumerate(is_rule), key=lambda p: p[1]) if ruled]


def cell_intervals(rules):
    return [(left[-1] + 3, right[0] - 2) for left, right in pairwise(rules)]


def recognize_pixmap(pixmap, tessdata, language, *, formula=False):
    import pymupdf

    if pixmap.colorspace != pymupdf.csRGB:
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pixmap)
    pixmap.set_dpi(OCR_DPI, OCR_DPI)
    recognized = pixmap.pdfocr_tobytes(language=language, tessdata=tessdata)
    with pymupdf.open("pdf", recognized) as result:
        page = result[0]
        if formula:
            words = page.get_text("words", sort=True)
            signs = [w for w in words if w[4] in {"×", "÷"} and 0.35 < w[0] / page.rect.width < 0.65]
            if len(signs) == 1:
                sign = signs[0]
                left = [word[4] for word in words if word[2] <= sign[0]]
                right = [word[4] for word in words if word[0] >= sign[2]]
                if left and right:
                    return f"({' '.join(left)}) {sign[4]} ({' '.join(right)})", "formula"
        return page.get_text("text", sort=True), "text"


def recognize_region(pixmap, tessdata, language):
    import pymupdf

    width, height, pixels = pixmap.width, pixmap.height, pixmap.samples
    horizontal = ruling_lines((pixels[y * width:(y + 1) * width] for y in range(height)), width * 0.66)
    vertical = ruling_lines((pixels[x::width] for x in range(width)), height * 0.66)
    if len(horizontal) < 3 or len(vertical) < 3:
        text, layout = recognize_pixmap(pixmap, tessdata, language, formula=True)
        return [line.strip() for line in text.splitlines() if line.strip()], layout, 0

    columns, rows = cell_intervals(vertical), cell_intervals(horizontal)
    if any(end - start < 8 for start, end in [*columns, *rows]):
        text, layout = recognize_pixmap(pixmap, tessdata, language, formula=True)
        return [line.strip() for line in text.splitlines() if line.strip()], layout, 0

    table = []
    unread_cells = 0
    padding = 18
    for top, bottom in rows:
        values = []
        for left, right in columns:
            source_rows = [pixels[y * width + left:y * width + right] for y in range(top, bottom)]
            if not any(min(scanline) < 145 for scanline in source_rows):
                values.append("")
                continue
            cell_width, cell_height = right - left + 2 * padding, bottom - top + 2 * padding
            white = b"\xff" * padding
            white_row = b"\xff" * cell_width
            content = b"".join(white + scanline + white for scanline in source_rows)
            padded = white_row * padding + content + white_row * padding
            cell = pymupdf.Pixmap(pymupdf.csGRAY, cell_width, cell_height, padded, False)
            text, _ = recognize_pixmap(cell, tessdata, language)
            value = " ".join(text.split())
            if not value:
                value = "[OCR 미인식]"
                unread_cells += 1
            values.append(value)
        if any(values):
            table.append(" | ".join(values))
    return table, "table", unread_cells


def page_heading_events(page):
    import pymupdf

    events = []
    for block in page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"]).lstrip()
            heading = article_heading(text)
            if heading:
                events.append((line["bbox"][1], heading[:2]))
            elif CHAPTER.match(text) or APPENDIX.match(text) or DELETED.match(text):
                events.append((line["bbox"][1], None))
    return sorted(events, key=lambda event: event[0])


def ocr_chunks(document, page_number, image_index, region, lines, heading, layout, unread_cells, count, budget):
    groups = []
    for text in lines:
        text = normalize_spaces(text)
        own_heading = article_heading(text) if layout == "text" else None
        if own_heading:
            heading = own_heading[:2]
        if own_heading or not groups:
            groups.append((heading, []))
        groups[-1][1].append(Line(page_number, len(groups[-1][1]), text))

    rows = []
    for heading, group in groups:
        art_no = title = None
        if heading:
            (number, suffix), title = heading
            art_no = f"제{number}조" + (f"의{suffix}" if suffix else "")
        prefix = search_heading(document["doc"], art_no, title)

        def indexed_tokens(text):
            return count(f"{prefix}\n{text}")

        if indexed_tokens("") >= budget:
            raise ValueError(f"{document['doc_id']}: OCR heading leaves no room for text")
        for part in pack_for_budget(Block("image_ocr", group), indexed_tokens, budget):
            text = joined(part)
            rows.append({
                "chunk_id": f"{document['doc_id']}#ocr-p{page_number:04d}-i{image_index:02d}-{len(rows) + 1:02d}",
                **{key: document[key] for key in ("doc_id", "doc", "doc_type", "split")},
                "kind": "image_ocr",
                "art_no": art_no, "art_title": title,
                "page_start": page_number, "page_end": page_number,
                "n_lines": len(part), "text": text, "n_tokens": count(text), "n_chars": len(text),
                "n_tokens_indexed": indexed_tokens(text), "has_image": True,
                "image_index": image_index, "image_bbox": [round(value, 2) for value in region],
                "ocr_layout": layout, "ocr_unread_cells": unread_cells, "ocr_needs_review": True,
                "description": "",
            })
    return rows


def ocr_document(path, document, count, budget, tessdata, language, stats):
    import pymupdf

    rows = []
    heading = None
    recognized_regions = {}
    toc = toc_pages(document["pages"]) if document["doc_type"] != "사례집" else set()
    with pymupdf.open(path) as source:
        images = [page.get_image_info(hashes=True) for page in source]
        occurrences = Counter(digest for infos in images for digest in {info["digest"] for info in infos})
        for page, infos in zip(source, images, strict=True):
            number = page.number + 1
            events = [] if number in toc or document["doc_type"] == "사례집" else page_heading_events(page)
            current = iter(events)
            event = next(current, None)
            seen = set()
            for index, info in enumerate(sorted(infos, key=lambda i: (i["bbox"][1], i["bbox"][0])), 1):
                stats["detected"] += 1
                region = pymupdf.Rect(info["bbox"]) & page.rect
                while event is not None and event[0] <= region.y0:
                    heading = event[1]
                    event = next(current, None)
                if min(region.width, region.height) < 25 or max(region.width, region.height) < 100:
                    stats["skipped_small"] += 1
                    continue
                repeated_on = occurrences[info["digest"]]
                if repeated_on > 1 and (region.y1 < page.rect.height * 0.15 or region.y0 > page.rect.height * 0.85):
                    stats["skipped_repeated_margin"] += 1
                    continue
                key = (tuple(region), info["digest"])
                if key in seen:
                    stats["skipped_duplicate_region"] += 1
                    continue
                seen.add(key)
                # 이 사례집의 본문에 반복해서 삽입된 배경과 서식 조각을 건너뛴다.
                if document["doc_id"] == CASEBOOK_ID and repeated_on >= 5:
                    stats["skipped_casebook_background"] += 1
                    continue
                native = re.sub(r"\s+", "", page.get_text(clip=region))
                try:
                    pixmap = page.get_pixmap(clip=region, dpi=OCR_DPI, colorspace=pymupdf.csGRAY, annots=False)
                    raster = (pixmap.width, pixmap.height, sha256(pixmap.samples_mv).digest())
                    if raster not in recognized_regions:
                        recognized_regions[raster] = recognize_region(pixmap, tessdata, language)
                    lines, layout, unread_cells = recognized_regions[raster]
                except Exception as error:
                    raise RuntimeError(f"{document['doc_id']} PDF page {number}, OCR image {index}: {error}") from error
                compact = re.sub(r"[\s|]+", "", "".join(lines)).replace("[OCR미인식]", "")
                if not any(character.isalnum() for character in compact):
                    stats["no_text"] += 1
                    continue
                if compact in native:
                    stats["already_searchable"] += 1
                    continue
                stats["recognized"] += 1
                stats["unread_table_cells"] += unread_cells
                rows.extend(ocr_chunks(document, number, index, region, lines, heading, layout, unread_cells, count, budget))
            if events:
                heading = events[-1][1]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf-dir", type=Path, default=Path("packages/data/raw/pdf"), help="PDF 폴더 (하위 폴더까지 찾는다)")
    parser.add_argument(
        "--manifest", type=Path,
        help=f"{MANIFEST_NAME} 경로. 주지 않으면 --pdf-dir 위 폴더, artifacts/processed 순으로 찾는다",
    )
    parser.add_argument(
        "--out", type=Path, default=artifacts_dir("retrieval"),
        help="청크 파일 폴더 (기본값: ARTIFACTS_DIR/retrieval. bm25 가 읽는 곳과 같다)",
    )
    parser.add_argument("--budget", type=int, default=1200, help="검색 머리말을 포함한 청크 최대 토큰")
    parser.add_argument("--part-limit", type=int, default=PART_LIMIT, help="항 · 문단 조각 최대 토큰")
    parser.add_argument("--tokenizer-json", type=Path)
    parser.add_argument(
        "--ocr-images", action=argparse.BooleanOptionalAction, default=False,
        help="이미지에서 OCR 청크를 다시 만든다 (기본값: 끔. 끄면 기존 ocr_chunks_*.jsonl 을 그대로 둔다)",
    )
    parser.add_argument("--ocr-tessdata", type=Path, help="Tesseract .traineddata 파일이 있는 디렉터리")
    parser.add_argument("--ocr-language", default="kor", help="Tesseract 언어 코드 (예: kor 또는 kor+eng)")
    args = parser.parse_args()

    if args.budget <= 0:
        parser.error("--budget must be positive")
    if not 0 < args.part_limit < args.budget:
        parser.error("--part-limit must be positive and smaller than --budget")

    try:
        documents = input_documents(args.pdf_dir, args.manifest)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    if not documents:
        parser.error(f"No PDFs found under {args.pdf_dir}")
    if len({document.doc_id for document in documents}) != len(documents):
        parser.error("Duplicate document IDs (같은 PDF 가 두 곳 이상에 있습니다)")

    tessdata = None
    if args.ocr_images:
        import pymupdf

        if not re.fullmatch(r"[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*", args.ocr_language):
            parser.error("--ocr-language must contain Tesseract language codes, such as kor or kor+eng")
        try:
            tessdata = pymupdf.get_tessdata(str(args.ocr_tessdata) if args.ocr_tessdata else None)
        except RuntimeError as error:
            parser.error(f"{error}. Set --ocr-tessdata to the directory containing kor.traineddata.")
        for language in args.ocr_language.split("+"):
            if not (Path(tessdata) / f"{language}.traineddata").is_file():
                parser.error(f"OCR language file missing: {language}.traineddata in {tessdata}")

    cache = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-4B-Instruct-2507"
    count = token_counter(args.tokenizer_json or next(cache.rglob("tokenizer.json"), None))
    chunks = []
    image_chunks = []
    ocr_stats = Counter()
    removed_by_reason = Counter()
    source_lines = removed_lines = 0

    for item in documents:
        path = item.path
        document, images = read_pdf(path, item.doc_id, item.doc, item.split)
        rows, audit, removed = chunk_document(document, images, count, args.budget, args.part_limit)
        chunks.extend(rows)
        source_lines += audit["source_lines"]
        removed_lines += audit["removed_lines"]
        removed_by_reason.update(removed)
        if args.ocr_images and images:
            image_chunks.extend(ocr_document(path, document, count, args.budget, tessdata, args.ocr_language, ocr_stats))

    report = {
        "input": "pdf_text_extraction",
        "documents": len(documents),
        "budget": args.budget,
        "part_limit": args.part_limit,
        "law_unit": "hang",
        "casebook_unit": "paragraph",
        "chunks": len(chunks),
        "chunks_by_split": dict(Counter(row["split"] for row in chunks)),
        "chunks_by_kind": dict(Counter(row["kind"] for row in chunks)),
        "max_indexed_tokens": max((row["n_tokens_indexed"] for row in chunks), default=0),
        "line_loss": 0,
        "overlap": 0,
        "source_lines": source_lines,  # 청크에 들어간 원문 줄 (지운 줄 제외)
        "removed_lines": removed_lines,
        "removed_by_reason": dict(removed_by_reason),
    }
    if args.ocr_images:
        report["input"] = "pdf_text_extraction_and_image_ocr"
        report["ocr"] = {
            "language": args.ocr_language, "dpi": OCR_DPI, "chunks": len(image_chunks),
            "chunks_by_split": dict(Counter(row["split"] for row in image_chunks)),
            "max_indexed_tokens": max((row["n_tokens_indexed"] for row in image_chunks), default=0),
            "images": dict(ocr_stats),
        }

    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        for name, rows in rows_by_file(chunks).items():
            write_jsonl(stage / f"chunks_{name}.jsonl", rows)
        if args.ocr_images:
            for name, rows in rows_by_file(image_chunks).items():
                write_jsonl(stage / f"ocr_chunks_{name}.jsonl", rows)
        (stage / "validation.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        for path in stage.iterdir():
            path.replace(args.out / path.name)

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
