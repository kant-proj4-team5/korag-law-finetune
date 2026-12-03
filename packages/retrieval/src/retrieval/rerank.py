"""리랭커: BM25 후보(벡터를 켜면 벡터 후보 포함)를 질문과 함께 읽어 순서를 다시 매긴다 (2026-12-03, 근거는 이 패키지 CLAUDE.md).

.env RETRIEVAL_RERANK=true 일 때만 torch · sentence-transformers 를 불러온다. 끄면(기본) 이 두 패키지 없이도 BM25 검색이 돈다.
리랭커 입력은 색인 본문(검색 머리말 + 관계법령 설명 + 본문)뿐이다. 문서 정보(metadata)는 넣지 않는다 (규칙 3).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol

from common.errors import IndexNotReadyError

log = logging.getLogger(__name__)

RERANKER_MODEL = "nlpai-lab/KURE-Reranker-nano"
RERANKER_REVISION = "8514b9e113f3b27c441ed9c2b50f81d80388b2fd"  # 2026-12-03 비교 실험에 쓴 리비전. 최종 평가 전에 바꾸지 않는다
RERANK_MAX_LENGTH = 512  # 질문 + 청크 토큰 상한 (넘으면 청크 뒷부분을 자르고 점수를 매긴다)
RERANK_BATCH_SIZE = 32
# '근거 없음' 기준: 리랭커 점수가 이 값보다 낮은 후보는 지문으로 쓰지 않고, 남는 후보가 없으면 빈 리스트(근거 없음)를 돌려준다.
# 2026-12-03 hybrid 측정(관련 질문 train 2,170 + dev 154, 직접 만든 관계없는 일상 질문 40): -4 에서 관계없는 질문 40/40 을 거르고
# 관련 질문은 2개(둘 다 근거를 못 찾던 문항)만 걸러 근거 쪽 포함률이 그대로다. 이 모델 · 리비전 · 입력 형식에 묶인 값이다.
RERANK_MIN_SCORE = -4.0


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """texts 와 같은 순서로 점수를 돌려준다. 클수록 질문과 가깝다."""
        ...


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder. GPU 가 있으면 fp16 으로, 없으면 CPU float32 로 돈다."""

    def __init__(
        self,
        model: str = RERANKER_MODEL,
        revision: str | None = RERANKER_REVISION,
        *,
        device: str | None = None,
        max_length: int = RERANK_MAX_LENGTH,
        batch_size: int = RERANK_BATCH_SIZE,
    ) -> None:
        try:
            import torch
            from sentence_transformers import CrossEncoder
        except ImportError as e:
            raise IndexNotReadyError(
                f"리랭커에 필요한 torch · sentence-transformers 가 설치되어 있지 않습니다: {e}"
            ) from e

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # CPU 는 float32 로 정한다. 정하지 않으면 transformers 5 가 모델 config 의 dtype 을 따른다
        model_kwargs = {"torch_dtype": torch.float16 if device.startswith("cuda") else torch.float32}
        try:
            self._model = CrossEncoder(
                model, revision=revision, device=device, max_length=max_length, model_kwargs=model_kwargs
            )
        except OSError as e:  # 내려받기 실패 · 오프라인인데 캐시에 없음
            raise IndexNotReadyError(f"리랭커 모델을 불러오지 못했습니다 ({model}@{revision}): {e}") from e
        self._batch_size = batch_size
        self.name = f"{model}@{revision}"
        log.info("리랭커: %s (device=%s, max_length=%d)", self.name, device, max_length)

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self._model.predict(
            [(query, text) for text in texts], batch_size=self._batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]
