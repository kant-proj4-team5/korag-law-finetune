"""gpt-5.6-luna 를 여러 번 부르는 명령의 터미널 출력: 진행도 로그와 로그 설정 (멈춘 것처럼 보이지 않고, 요청마다 줄이 쌓이지 않게)."""

from __future__ import annotations

import logging
import math
import threading
import time
from http import HTTPStatus

logger = logging.getLogger(__name__)

STEPS = 20
"""전체를 몇 번에 나눠 알릴지. 5% 마다 한 줄."""
HTTP_LOGGERS = ("httpx", "httpx2")
"""요청마다 'HTTP Request: … 200 OK' 를 INFO 로 찍는 HTTP 라이브러리 (openai · ragas 가 쓴다)."""


def configure_logging() -> None:
    """명령줄 실행의 로그 설정: INFO 이상을 찍되, HTTP 요청 줄은 응답이 200 이 아닐 때만 찍는다."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in HTTP_LOGGERS:
        logging.getLogger(name).addFilter(_not_ok_response)


def _not_ok_response(record: logging.LogRecord) -> bool:
    # httpx 의 요청 줄: 'HTTP Request: %s %s "%s %d %s"' (방법, 주소, HTTP 버전, 상태 코드, 이유)
    match record.args:
        case (_, _, _, int() as status, _):
            return status != HTTPStatus.OK
    return True


class Progress:
    """끝난 건수를 세고 STEPS 번에 나눠 '작업 n/전체 · 지난 시간 · 남은 시간' 을 로그로 남긴다. 여러 스레드에서 불러도 된다.

    예)
        progress = Progress("답변 판정", len(asks))
        for ask in asks:
            ...
            progress.tick()
    """

    def __init__(self, what: str, total: int) -> None:
        self._what = what
        self._total = total
        self._step = max(1, math.ceil(total / STEPS))
        self._done = 0
        self._start = time.monotonic()
        self._lock = threading.Lock()
        if total:
            logger.info("%s: %d건 시작", what, total)

    def tick(self) -> None:
        """한 건이 끝났다. 알릴 차례면 로그를 남긴다."""
        with self._lock:
            self._done += 1
            done = self._done
        if done % self._step and done != self._total:
            return
        elapsed = time.monotonic() - self._start
        left = elapsed / done * (self._total - done)
        logger.info(
            "%s %d/%d (%d%%) · %s 지남 · 약 %s 남음",
            self._what,
            done,
            self._total,
            done * 100 // self._total,
            _duration(elapsed),
            _duration(left),
        )


def _duration(seconds: float) -> str:
    minutes, sec = divmod(round(seconds), 60)
    return f"{minutes}분 {sec}초" if minutes else f"{sec}초"
