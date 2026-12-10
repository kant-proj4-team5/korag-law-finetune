"""Colab 노트북이 함께 쓰는 입력 형식 (code.zip 맨 위에 들어간다).

두 노트북이 같은 함수로 지문을 만들어야 학습 · 평가와 노트북끼리 모델 입력이 같다.

- A 형식 (컨텍스트 비교 노트북의 base_pdf): 근거 쪽 PDF 본문 + 기존 프롬프트 (build_messages_pdf, 2026-12-04 고정)
- B 형식 (B-1 · B-2, 학습 데이터): 문항의 gold_chunks(골든데이터셋 contexts) + 서비스 프롬프트 (generation.prompt.build_messages)

B 형식의 지문은 팀 학습 입력(app.cli build-sft-data, 2026-12-05 #47)과 같다. 학습 데이터만 지문 순서를 문항마다 섞는다
(shuffle_train_passages, 2026-12-07 #69). 평가(B-1 · B-2)와 val loss 문항은 데이터 순서 그대로다.
생성 모듈 프롬프트가 바뀌면 code.zip 만 다시 만든다.
데이터 모듈의 정제가 확정되면 PdfPages 가 그것을 import 하도록 바꾼다.
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable, Sequence
from pathlib import Path

import pymupdf

from common.types import GoldChunk, Passage

LAW_HEADER = re.compile(r"^\s*법제처\s+\d+\s+국가법령정보센터\s*$")
PAGE_NUMBER = re.compile(r"^\s*[-–]?\s*\d{1,4}\s*[-–]?\s*$")

PDF_SYSTEM_PROMPT = (
    "주어진 문서를 근거로 질문에 답하세요. 질문에 필요한 조건과 방법을 빠뜨리지 말고, "
    "본문의 표현을 최대한 유지하여 간결하게 답하세요. 문서에 없는 내용을 추가하지 마세요. 답만 출력하세요."
)
"""A 형식의 기존 지시문. 2026-12-04 generation/prompt.py 의 SYSTEM_PROMPT 를 그대로 옮겨 고정했다."""
SHUFFLE_SALT = "sft-passages-v1"
"""학습 입력 지문을 섞는 시드의 앞부분. app.cli.SHUFFLE_SALT 와 같은 값이어야 팀 학습 데이터와 지문 순서가 같다."""


def clean(text: str) -> str:
    """머리말 · 쪽 번호만 있는 줄 · 빈 줄을 지운다."""
    lines = (line.strip() for line in text.splitlines())
    return "\n".join(s for s in lines if s and not LAW_HEADER.match(s) and not PAGE_NUMBER.match(s))


def bigrams(text: str) -> set[str]:
    """공백을 뺀 2글자 조각."""
    t = re.sub(r"\s+", "", text)
    return {t[i : i + 2] for i in range(len(t) - 1)}


def answer_overlap(answer: str, page_text: str) -> float:
    """참고 답의 2글자 조각 중 근거 본문에 있는 비율 (0~1). 학습 문항 기록에만 남긴다 (거르지 않는다)."""
    target = bigrams(answer)
    return len(target & bigrams(page_text)) / len(target) if target else 0.0


class PdfPages:
    """PDF 폴더에서 문서 · 쪽 본문을 꺼낸다. 같은 문서는 한 번만 연다."""

    def __init__(self, pdf_dir: Path) -> None:
        self._pdf_dir = Path(pdf_dir)
        self._docs: dict[str, pymupdf.Document] = {}
        self._texts: dict[tuple[str, int], str] = {}  # 사례집처럼 한 쪽을 여러 문항이 쓰므로 한 번만 꺼낸다

    def text(self, source: str, page: int) -> str:
        """정제한 쪽 본문. page 는 1부터 (pymupdf 는 0부터)."""
        if (source, page) not in self._texts:
            if source not in self._docs:
                self._docs[source] = pymupdf.open(self._pdf_dir / source)
            self._texts[(source, page)] = clean(self._docs[source][page - 1].get_text())
        return self._texts[(source, page)]

    def gold_passages(self, doc_id: str, source: str, pages: list[int]) -> list[Passage]:
        """근거 쪽마다 지문 하나 (평가 · 학습 공통 모양)."""
        return [
            Passage(chunk_id=f"{doc_id}-p{pg}-full", doc_id=doc_id, source=source, page=pg, text=self.text(source, pg))
            for pg in pages
        ]

    def source_passages(self, sources: list[dict]) -> list[Passage]:
        """문항의 sources(골든데이터셋 · QAItem 형식) 순서대로 근거 쪽마다 지문 하나."""
        return [p for s in sources for p in self.gold_passages(s["doc_id"], s["doc"], s["pages"])]


def build_messages_pdf(question: str, passages: list[Passage]) -> list[dict]:
    """A 형식 프롬프트 (2026-12-04 generation.prompt.build_messages 와 같은 모양으로 고정). 생성 모듈이 바뀌어도 그대로다."""
    context = "\n\n".join(f"[S{i}] ({p.source} {p.page}쪽)\n{p.text}" for i, p in enumerate(passages, start=1))
    return [
        {"role": "system", "content": PDF_SYSTEM_PROMPT},
        {"role": "user", "content": f"본문:\n{context}\n\n질문: {question.strip()}"},
    ]


def chunk_passages(gold_chunks: Iterable[GoldChunk]) -> list[Passage]:
    """B 형식 지문: 문항의 gold_chunks(근거 청크 + 일부러 넣은 오답 청크)를 데이터에 적힌 순서 그대로.

    평가(B-1 · B-2)는 이 순서를 쓰고, 학습 데이터는 shuffle_train_passages 로 섞는다. 검색을 거치지 않아 점수 · 순위는 비운다.
    """
    return [
        Passage(chunk_id=c.chunk_id, doc_id=c.doc_id, source=c.doc, page=c.pages[0], pages=c.pages, text=c.chunk_text)
        for c in gold_chunks
    ]


def shuffle_train_passages(qid: str, passages: Sequence[Passage]) -> list[Passage]:
    """학습 입력 지문: passages 를 문항 id 로 시드를 고정해 섞은 새 목록. app.cli._chunk_passages 와 같은 순서가 나온다.

    모델이 "첫 지문 = 근거"라는 지름길을 배우지 않게 한다 (팀 결정 2026-12-07). 문자열 시드라 PYTHONHASHSEED 와 상관없다.
    """
    out = list(passages)
    random.Random(f"{SHUFFLE_SALT}:{qid}").shuffle(out)
    return out
