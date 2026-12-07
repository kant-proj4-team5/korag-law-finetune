"""BM25 검색기. 청크를 검색 머리말과 함께 색인하고, 같은 조 · 같은 사례 조각을 한 지문으로 묶어 순위대로 돌려준다.

색인 단위
- chunking.py 가 만든 청크(artifacts/retrieval/chunks_*.jsonl, ocr_chunks_*.jsonl)가 있는 문서는 청크로 색인한다.
  청크 파일에 없는 문서는 페이지를 500자 조각으로 나눠 색인한다 (목업 · 테스트 코퍼스).
- 색인 본문은 search_heading(문서명 · 조 번호 · 조 제목 / 안건번호 · 질의제목) + description(관계법령) + text 이다.
- 코퍼스 Page 의 doc_type · metadata 는 지문(Passage)에 그대로 옮기기만 하고 색인하지 않는다
  (metadata.parquet 의 파일 이름에 train · validation 이 들어 있어 평가 문서가 드러난다. 루트 CLAUDE.md 규칙 3).
- 토큰화: 어절 + 한글 2글자 조각. '가동률'과 '가동률은'이 같은 조각으로 검색된다.

리랭커 (선택, rerank.py)
- 리랭커를 주면 BM25 점수 상위 RERANK_CANDIDATES 개(k 가 크면 2k개)를 리랭커 점수 내림차순으로 다시 정렬한다(같은 점수는 BM25 순서).
  (2026-12-07 20 → 30. 골든 dev 202 · train_hard 2,711 에서 근거 청크 recall 이 올랐고, 리랭커 시간은 질문당 약 27% 는다.)
  지문 점수는 리랭커 점수다. 아래 조립 규칙은 그대로다. BM25 점수가 0 인 청크는 후보에 넣지 않는다.
- 근거 없음: 리랭커 점수가 RERANK_MIN_SCORE(-4) 보다 낮은 후보는 버린다. 남는 후보가 없으면 빈 리스트를 돌려준다
  (서비스는 모델을 부르지 않고 no_context 로 답한다). 리랭커를 끈 BM25 단독에는 이 기준이 없다.

벡터 후보 (선택, vector.py · .env RETRIEVAL_VECTOR=true)
- 벡터 색인(Qdrant)을 주면 질문과 의미가 가까운 청크 vector_k 개(기본 10)를 후보에 더한다. BM25 점수가 0 이어도 들어올 수 있다.
- 순서: 리랭커가 있으면 BM25 후보 뒤에 벡터 후보(BM25 후보에 없는 것)를 붙여 리랭커가 정한다.
  리랭커가 없으면 RRF 로 두 순위를 섞는다: 점수 = BM25 비율 / (RRF_K + BM25 순위) + 벡터 비율 / (RRF_K + 벡터 순위).
  한쪽에만 있으면 그쪽 몫만 더한다. 같은 점수는 BM25 순서. 지문 점수는 RRF 점수다. 비율은 rrf_weights (기본 1:1).

지문 조립 (생성 파트는 지문 순서를 바꾸지 않으므로 묶음과 순서는 여기서 끝낸다)
- 점수 상위 CANDIDATES 개를 후보로 순위대로 본다. 같은 group(같은 조 · 같은 사례)의 후보 조각은 첫 조각 자리에서
  원문 순서로 한 지문에 합친다. 떨어진 곳에는 '(중략)' 을 넣고, 한 조각만 비면 그 조각을 채운다.
- 같은 조의 항이 상위 EXPAND_WINDOW 개 안에 2개 이상(리랭커를 켜면 1개 이상)이고 조 전체가 ARTICLE_LIMIT 토큰 이하이면
  조 전체를 넣는다. 리랭커만 1개로 낮춘 것은 2026-12-07 골든 dev · train_hard 로 잰 결과이고, BM25 단독 · RRF 는 재지 않아 그대로다.
- 사례집 조각이 들어오면 그 사례의 회답을 함께 넣는다 (원문 순서라 회답이 앞에 온다).
- 지문 예산 가드: 지문 합계가 PASSAGE_BUDGET 토큰을 넘게 되는 지문은 건너뛰고 다음 지문을 넣는다 (순서는 그대로).
  합친 지문이 넘으면 가장 점수 높은 조각만으로 다시 넣어 본다. 지문 하나의 토큰은 청크 파일의 n_tokens(Qwen3-14B
  토크나이저)로 센 본문 추정치에, 생성 프롬프트가 지문마다 붙이는 머리말 '[S1] (파일명 쪽)' 몫(HEADER_TOKENS + 파일명
  글자 수)을 더한 상한이다. 페이지 조각(토큰 수 없음)은 가드를 적용하지 않는다. 최종 입력 한도(common MAX_INPUT_TOKENS, 2026-12-03 2,560)는 생성 파트가 다시 확인한다.
- 합친 지문의 점수는 그 자리를 정한 조각(묶음에서 가장 높은 후보)의 점수, page 는 원문 순서 첫 조각의 쪽, pages 는
  모든 조각이 걸친 쪽 전부(오름차순, 중복 없음, #42 계약), chunk_id 는 '문서ID#순번+순번' (예: d_c11bcef7#0013+0016) 이다.
  청크 지문의 pages 는 청크 행의 pages (OCR 청크처럼 칸이 없으면 [page_start]). 결과는 점수 내림차순, rank 1부터, 최대 k개.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from unicodedata import normalize

from rank_bm25 import BM25Plus

from common.errors import DataValidationError, IndexNotReadyError, RetrievalError
from common.io import artifacts_dir, read_jsonl
from common.types import Page, Passage

from .langchain_adapter import LangChainRetriever
from .rerank import RERANK_MIN_SCORE, Reranker
from .vector import PAYLOAD_FIELDS, VECTOR_K, VectorIndex

log = logging.getLogger(__name__)

WORD = re.compile(r"[가-힣]+|[a-z0-9]+")
PAGE_CHUNK_CHARS = 500
CHUNK_FILES = ("chunks_train.jsonl", "chunks_val.jsonl", "ocr_chunks_train.jsonl", "ocr_chunks_val.jsonl")
ORDER = re.compile(r"#(\d+)$")  # 문서 안 순번 (chunking.py 의 chunk_id '문서ID#0012'). OCR 청크에는 없다

CANDIDATES = 20  # 지문을 고르는 후보 수 (BM25 단독 · RRF)
RERANK_CANDIDATES = 30  # 리랭커를 켤 때 BM25 후보 수 (2026-12-07 20 에서 올림)
RRF_K = 60  # RRF 상수 (보통 쓰는 값). 순위가 낮아질수록 몫이 줄어드는 정도
RRF_WEIGHTS = (1.0, 1.0)  # 리랭커를 끌 때 (BM25 비율, 벡터 비율). 2026-12-03 우선 1:1, 비율은 나중에 조절한다
EXPAND_WINDOW = 10  # 같은 조의 항이 이 안에 EXPAND_MIN_HITS 개 이상이면 조 전체로 넓힌다
EXPAND_MIN_HITS = 2  # BM25 단독 · RRF
RERANK_EXPAND_MIN_HITS = 1  # 리랭커를 켤 때 (2026-12-07 2 에서 낮춤)
ARTICLE_LIMIT = 700  # 조 전체로 넓히는 최대 토큰
PASSAGE_BUDGET = 1600  # 지문 합계 예산 (지문 머리말 포함. 지시문 · 질문 · 템플릿을 더해 MAX_INPUT_TOKENS 안에 들도록. 2026-12-07 입력 한도 2,560 에 맞춰 1,200 에서 올림)
GAP = "(중략)"
# Qwen3-14B 토크나이저로 잰 값 (2026-12-02): 조각을 줄바꿈으로 이으면 1토큰, '\n(중략)\n' 은 5토큰이 는다.
JOIN_TOKENS = 1
GAP_TOKENS = 5
# 생성 파트 prompt.format_passages 가 지문마다 붙이는 머리말 '[S12] (파일명 345쪽)' 과 지문 사이 빈 줄.
# 파일명을 뺀 몫은 최대 10토큰, 파일명은 글자당 1토큰 이하였다 (2026-12-02, 파일명 104개 · 지문 번호 20까지 · 쪽 999까지).
HEADER_TOKENS = 12
CASE_KINDS = {"질의요지", "회답", "이유", "관계법령"}


def tokenize(text: str) -> list[str]:
    tokens = []
    for word in WORD.findall(normalize("NFC", text).casefold()):
        tokens.append(word)
        # '가동률'과 '가동률은'이 같은 글자 쌍으로 검색되도록 한다.
        if "가" <= word[0] <= "힣" and len(word) > 2:
            tokens.extend(word[i:i + 2] for i in range(len(word) - 1))
    return tokens


@dataclass(frozen=True, eq=False)  # 같은 객체끼리만 같다 (조각 중복 제거에 쓴다)
class Chunk:
    """색인 단위 하나. passage 는 점수 · 순위 없이 둔다."""

    passage: Passage
    index_text: str
    group: str | None = None  # 같은 조 · 같은 사례 조각 묶음
    kind: str | None = None  # hang · 이유 · 회답 · 관계법령 · page …
    order: int | None = None  # 문서 안 순번
    head: str = ""  # 합칠 때 둘째 조각부터 지우는 머리말 ('제5조(제목) ', '[안건 23-0013 이유]')
    n_tokens: int | None = None  # text 의 토큰 수 (청크 파일 값)
    fields: dict = field(default_factory=dict)  # 벡터 DB payload 로 옮길 청크 파일 필드 (PAYLOAD_FIELDS 만)


def page_passages(page: Page) -> Iterator[Passage]:
    start = 0
    while start < len(page.text):
        end = min(start + PAGE_CHUNK_CHARS, len(page.text))
        if end < len(page.text):
            midpoint = start + PAGE_CHUNK_CHARS // 2
            boundary = max(
                page.text.rfind("\n", midpoint, end),
                page.text.rfind(" ", midpoint, end),
            )
            if boundary != -1:
                end = boundary + 1

        text = page.text[start:end].strip()
        if text:
            yield Passage(
                chunk_id=f"{page.doc_id}-p{page.page}-{start}",
                doc_id=page.doc_id,
                source=page.source,
                page=page.page,
                pages=[page.page],  # 페이지 조각은 한 쪽 안에서 자른다 (#42 계약: 걸친 쪽을 모두 넣는다)
                text=text,
                doc_type=page.doc_type,
                metadata=page.metadata,
            )
        start = end


def plain_chunk(passage: Passage) -> Chunk:
    return Chunk(passage=passage, index_text=f"{Path(passage.source).stem} {passage.text}")


def row_chunk(row: dict, page: Page | None = None) -> Chunk:
    """chunking.py 청크 행 → Chunk. page(코퍼스에서 같은 문서의 페이지)를 주면 그 파일명을 출처로 쓰고,
    문서 정보(doc_type · metadata)를 지문에 그대로 옮긴다 (계약). 문서 정보는 색인 본문에 넣지 않는다."""
    passage = Passage(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        source=page.source if page else row["doc"],
        page=row["page_start"],
        pages=row.get("pages") or [row["page_start"]],  # OCR 청크 파일에는 pages 칸이 없다 (한 쪽짜리)
        text=row["text"],
        doc_type=page.doc_type if page else None,
        metadata=page.metadata if page else None,
    )
    kind = row.get("kind")
    if row.get("art_no"):
        heading = " ".join(x for x in (Path(row["doc"]).stem, row["art_no"], row.get("art_title")) if x)
    else:
        heading = Path(row["doc"]).stem
    heading = row.get("search_heading") or heading
    if kind == "hang" and row.get("art_no"):
        head = f"{row['art_no']}({row['art_title']}) " if row.get("art_title") else f"{row['art_no']} "
    elif kind in CASE_KINDS and row.get("case_ids"):
        head = f"[안건 {', '.join(row['case_ids'])} {kind}]"
    else:
        head = ""
    order = ORDER.search(row["chunk_id"])
    return Chunk(
        passage=passage,
        index_text=" ".join(x for x in (heading, row.get("description"), row["text"]) if x),
        group=row.get("group"),
        kind=kind,
        order=int(order[1]) if order else None,
        head=head,
        n_tokens=row.get("n_tokens"),
        fields={key: row[key] for key in PAYLOAD_FIELDS if row.get(key) is not None},
    )


def read_chunk_rows(directory: Path) -> list[dict]:
    """청크 파일을 읽는다. 없는 파일은 건너뛰고(빈 OCR 파일 포함), 형식이 틀리면 DataValidationError."""
    rows = []
    for name in CHUNK_FILES:
        path = directory / name
        if not path.is_file():
            continue
        for row in read_jsonl(path, allow_empty=True):
            if not all(key in row for key in ("chunk_id", "doc_id", "doc", "page_start", "text")):
                raise DataValidationError(f"청크 형식이 잘못됐습니다: {path} ({row.get('chunk_id')})")
            rows.append(row)
    return rows


def strip_head(chunk: Chunk) -> str:
    text = chunk.passage.text
    if chunk.head and text.startswith(chunk.head):
        text = text[len(chunk.head):].lstrip(" ")
        if text.startswith("\n"):
            text = text[1:]
    return text


def header_tokens(passage: Passage) -> int:
    """생성 프롬프트가 지문마다 더하는 머리말 · 빈 줄의 토큰 상한 (파일명을 글자당 1토큰으로 센다)."""
    return HEADER_TOKENS + len(passage.source)


class BM25Retriever:
    def __init__(
        self,
        corpus: Sequence[Page | Passage | Chunk],
        *,
        merge: bool = True,
        budget: int | None = PASSAGE_BUDGET,
        reranker: Reranker | None = None,
        rerank_min_score: float | None = RERANK_MIN_SCORE,
        vector: VectorIndex | None = None,
        vector_k: int = VECTOR_K,
        rrf_weights: tuple[float, float] = RRF_WEIGHTS,
    ) -> None:
        chunks: list[Chunk] = []
        for item in corpus:
            if isinstance(item, Page):
                chunks.extend(plain_chunk(passage) for passage in page_passages(item))
            elif isinstance(item, Passage):
                chunks.append(plain_chunk(item))
            else:
                chunks.append(item)

        indexed = [(chunk, tokens) for chunk in chunks if chunk.passage.text.strip() and (tokens := tokenize(chunk.index_text))]
        if not indexed:
            raise IndexNotReadyError("검색할 지문이 없습니다.")

        self._chunks: tuple[Chunk, ...]
        self._chunks, tokens = zip(*indexed, strict=True)
        if len({c.passage.chunk_id for c in self._chunks}) != len(self._chunks):
            raise DataValidationError("검색 청크 ID가 중복됩니다.")

        self._groups: dict[str, list[Chunk]] = {}
        for chunk in self._chunks:
            if chunk.group:
                self._groups.setdefault(chunk.group, []).append(chunk)
        for members in self._groups.values():
            members.sort(key=lambda c: (c.order is None, c.order or 0, c.passage.chunk_id))

        self._merge = merge
        self._budget = budget
        self._reranker = reranker
        self._rerank_min_score = rerank_min_score
        self._by_id = {chunk.passage.chunk_id: i for i, chunk in enumerate(self._chunks)}
        self._vector = vector
        self._vector_k = vector_k
        self._rrf_weights = rrf_weights
        if vector is not None:
            # 임베딩 본문은 색인 본문이다. payload 는 출처 · 본문 · 청크 파일 필드이고, 문서 정보(doc_type · metadata)와
            # split 은 넣지 않는다 (PR #19 계약, 규칙 3. vector.py 가 한 번 더 막는다).
            vector.sync([
                (c.passage.chunk_id, c.index_text,
                 {"doc_id": c.passage.doc_id, "source": c.passage.source, "page": c.passage.page,
                  "text": c.passage.text, **c.fields})
                for c in self._chunks
            ])
        # delta=0이면 쿼리 토큰과 겹치지 않는 지문의 점수는 0이다.
        self._index = BM25Plus(tokens, delta=0)

    @classmethod
    def from_corpus(cls, corpus: Sequence[Page], directory: Path | None = None, **options) -> BM25Retriever:
        """데이터 파트의 페이지 목록으로 만든다. 청크 파일에 있는 문서는 청크로, 나머지 문서는 페이지 조각으로 색인한다.
        검색 대상 문서는 코퍼스가 정한다 (청크 파일에만 있는 문서는 넣지 않는다)."""
        if not corpus:
            raise IndexNotReadyError("검색할 코퍼스가 비어 있습니다.")
        directory = directory or artifacts_dir("retrieval")
        docs: dict[str, Page] = {}  # 문서마다 첫 페이지 (같은 문서의 쪽은 파일명 · 문서 정보가 같다)
        for page in corpus:
            docs.setdefault(page.doc_id, page)
        rows = [row for row in read_chunk_rows(directory) if row["doc_id"] in docs]
        renamed = {row["doc_id"] for row in rows if row["doc"] != docs[row["doc_id"]].source}
        if renamed:
            log.warning("청크 파일과 코퍼스의 파일명이 다른 문서 %d개: 코퍼스 파일명을 출처로 씁니다", len(renamed))
        chunked = {row["doc_id"] for row in rows}
        pages = [page for page in corpus if page.doc_id not in chunked]
        log.info("검색 색인: 청크 문서 %d개 (청크 %d개), 페이지 조각 문서 %d개", len(chunked), len(rows),
                 len({page.doc_id for page in pages}))
        return cls([row_chunk(row, docs[row["doc_id"]]) for row in rows] + pages, **options)

    @classmethod
    def from_chunks(cls, directory: Path, **options) -> BM25Retriever:
        """청크 파일만으로 만든다 (실험용)."""
        rows = read_chunk_rows(directory)
        if not rows:
            raise IndexNotReadyError(f"청크 파일이 없습니다: {directory}")
        return cls([row_chunk(row) for row in rows], **options)

    def retrieve(self, query: str, k: int) -> list[Passage]:
        if not query.strip():
            raise RetrievalError("질문이 비어 있습니다.")

        tokens = list(dict.fromkeys(tokenize(query)))
        if not tokens or k <= 0:
            return []

        scores = self._index.get_scores(tokens)
        bm25_ranked = sorted(
            (i for i, score in enumerate(scores) if score > 0),
            key=lambda i: (-scores[i], self._chunks[i].passage.chunk_id),
        )[:max(RERANK_CANDIDATES if self._reranker is not None else CANDIDATES, 2 * k)]
        vector_ranked = self._vector_ranking(query) if self._vector is not None else []
        if not bm25_ranked and not vector_ranked:
            return []  # 근거가 없으면 빈 리스트 (리랭커를 부르지 않는다)

        if self._reranker is not None:  # 리랭커 켬: BM25 후보 뒤에 벡터 후보를 붙여 리랭커가 순서를 정한다
            candidates = self._rerank(query, list(dict.fromkeys(bm25_ranked + vector_ranked)))
            if not candidates:
                log.info("근거 없음: 리랭커 점수가 모두 %s 미만 (%r)", self._rerank_min_score, query)
                return []
        elif vector_ranked:  # 리랭커 끔 + 벡터 켬: RRF 로 두 순위를 섞는다
            candidates = self._rrf(bm25_ranked, vector_ranked)
        else:  # BM25 만
            candidates = [(self._chunks[i], float(scores[i])) for i in bm25_ranked]

        passages: list[Passage] = []
        used: set[str] = set()
        done_groups: set[str] = set()
        total = 0
        for position, (chunk, score) in enumerate(candidates):
            if len(passages) >= k:
                break
            if chunk.passage.chunk_id in used or (self._merge and chunk.group in done_groups):
                continue
            options = [self._group_pieces(position, candidates)] if self._merge and chunk.group else []
            if [chunk] not in options:
                options.append([chunk])  # 합친 지문이 예산을 넘으면 이 조각만
            for pieces in options:
                text, n_tokens = self._join(pieces)
                cost = None if n_tokens is None else n_tokens + header_tokens(chunk.passage)
                if self._budget is not None and cost is not None and total + cost > self._budget:
                    continue  # 지문 예산 가드: 건너뛰고 다음 후보로
                passages.append(self._passage(pieces, text, score))
                used.update(piece.passage.chunk_id for piece in pieces)
                total += cost or 0
                if chunk.group:
                    done_groups.add(chunk.group)
                break

        return [p.model_copy(update={"rank": rank}) for rank, p in enumerate(passages, start=1)]

    def _vector_ranking(self, query: str) -> list[int]:
        """벡터 상위 vector_k 개의 청크 번호 (벡터 순서)."""
        ranked = []
        for chunk_id in self._vector.search(query, self._vector_k):
            i = self._by_id.get(chunk_id)
            if i is None:
                raise RetrievalError(f"벡터 색인에 지금 청크에 없는 chunk_id 가 있습니다: {chunk_id}")
            ranked.append(i)
        return list(dict.fromkeys(ranked))

    def _rrf(self, bm25_ranked: list[int], vector_ranked: list[int]) -> list[tuple[Chunk, float]]:
        """RRF: 순위마다 비율 / (RRF_K + 순위) 를 더한 점수 내림차순. 같은 점수는 BM25 후보가 먼저 (정렬이 안정적이다)."""
        bm25_weight, vector_weight = self._rrf_weights
        fused: dict[int, float] = {}
        for weight, ranked in ((bm25_weight, bm25_ranked), (vector_weight, vector_ranked)):
            for rank, i in enumerate(ranked, start=1):
                fused[i] = fused.get(i, 0.0) + weight / (RRF_K + rank)
        order = sorted(fused, key=lambda i: -fused[i])
        return [(self._chunks[i], fused[i]) for i in order]

    def _rerank(self, query: str, ranked: list[int]) -> list[tuple[Chunk, float]]:
        """BM25 후보(순위순 청크 번호)를 리랭커 점수 내림차순으로. 같은 점수는 BM25 순서를 지킨다 (정렬이 안정적이다).
        리랭커 점수가 rerank_min_score 보다 낮은 후보는 뺀다 (근거 없음 기준)."""
        chunks = [self._chunks[i] for i in ranked]
        try:
            rerank_scores = self._reranker.score(query, [chunk.index_text for chunk in chunks])
        except Exception as e:  # 모델 실행 실패 (메모리 부족 등)
            raise RetrievalError(f"리랭커 점수 계산에 실패했습니다: {e}") from e
        if len(rerank_scores) != len(chunks):
            raise RetrievalError(f"리랭커 점수 수({len(rerank_scores)})가 후보 수({len(chunks)})와 다릅니다.")
        order = sorted(range(len(chunks)), key=lambda j: -rerank_scores[j])
        if self._rerank_min_score is not None:
            order = [j for j in order if rerank_scores[j] >= self._rerank_min_score]
        return [(chunks[j], float(rerank_scores[j])) for j in order]

    def _group_pieces(self, position: int, candidates: list[tuple[Chunk, float]]) -> list[Chunk]:
        """후보 position 의 묶음에서 지문에 넣을 조각 (원문 순서). 넣는 우선순위는 점수 순 후보 → 회답 → 빈 한 조각이고,
        추정 토큰이 지문 예산을 넘는 조각은 넣지 않는다."""
        chunk = candidates[position][0]
        members = self._groups[chunk.group]
        hits = [c for c, _ in candidates if c.group == chunk.group]
        top_hits = [c for c, _ in candidates[:EXPAND_WINDOW] if c.group == chunk.group]

        priority: list[Chunk] = list(hits)
        min_hits = RERANK_EXPAND_MIN_HITS if self._reranker is not None else EXPAND_MIN_HITS
        if chunk.kind == "hang" and len(top_hits) >= min_hits:
            whole = self._tokens(members, gaps=0)
            if whole is not None and whole <= ARTICLE_LIMIT:
                priority = members  # 조 전체
        if any(c.kind in CASE_KINDS for c in hits):
            priority += [c for c in members if c.kind == "회답"]
        orders = sorted(c.order for c in priority if c.order is not None)
        by_order = {c.order: c for c in members}
        priority += [by_order[a + 1] for a, b in zip(orders, orders[1:]) if b - a == 2 and a + 1 in by_order]

        chosen: list[Chunk] = []
        header = header_tokens(chunk.passage)
        for piece in dict.fromkeys(priority):  # 순서를 지키며 중복 제거
            if piece in chosen:
                continue
            trial = sorted(chosen + [piece], key=lambda c: (c.order or 0, c.passage.chunk_id))
            n_tokens = self._join(trial)[1]
            if not chosen or self._budget is None or n_tokens is None or n_tokens + header <= self._budget:
                chosen = trial
        return chosen

    @staticmethod
    def _tokens(pieces: list[Chunk], gaps: int) -> int | None:
        if any(piece.n_tokens is None for piece in pieces):
            return None
        return sum(piece.n_tokens for piece in pieces) + JOIN_TOKENS * (len(pieces) - 1) + GAP_TOKENS * gaps

    @classmethod
    def _join(cls, pieces: list[Chunk]) -> tuple[str, int | None]:
        """조각을 원문 순서로 잇는다. 이어지는 같은 종류 조각의 머리말은 지우고, 떨어진 곳에는 (중략)을 넣는다.
        토큰 수는 조각 토큰 수의 합에 이음 · (중략) 몫을 더한 추정치(머리말을 지운 만큼 실제보다 크거나 같다)."""
        parts, gaps = [], 0
        for previous, piece in zip([None, *pieces], pieces):
            if previous is None:
                parts.append(piece.passage.text)
                continue
            if previous.order is None or piece.order is None or piece.order != previous.order + 1:
                parts.append(GAP)
                gaps += 1
            parts.append(strip_head(piece) if piece.kind == previous.kind else piece.passage.text)
        return "\n".join(parts), cls._tokens(pieces, gaps)

    @staticmethod
    def _passage(pieces: list[Chunk], text: str, score: float) -> Passage:
        first = pieces[0].passage
        if len(pieces) == 1:
            return first.model_copy(update={"score": score})
        if all(piece.order is not None for piece in pieces):
            chunk_id = f"{first.doc_id}#" + "+".join(f"{piece.order:04d}" for piece in pieces)
        else:
            chunk_id = "+".join(piece.passage.chunk_id for piece in pieces)
        # model_copy 는 계약 검사(정렬 · 중복 정리)를 거치지 않으므로 조각들의 쪽을 직접 정리해 넣는다.
        pages = sorted({n for piece in pieces for n in piece.passage.all_pages})
        return first.model_copy(update={"chunk_id": chunk_id, "text": text, "score": score, "pages": pages})

    def as_langchain(self, k: int) -> LangChainRetriever:
        return LangChainRetriever(search=self, k=k)
