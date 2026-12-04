"""글자 비교에 쓰는 작은 함수 (분리 검사 · 자동 보조 지표가 같이 쓴다)."""

from __future__ import annotations

import re

_WS = re.compile(r"\s+")


def squash(text: str) -> str:
    """공백 · 줄바꿈을 모두 지운 글자열. PDF 추출마다 달라지는 공백을 무시하고 비교할 때 쓴다."""
    return _WS.sub("", text)


def bigrams(text: str) -> set[str]:
    """공백을 뺀 2글자 조각."""
    t = squash(text)
    return {t[i : i + 2] for i in range(len(t) - 1)}
