"""팀 공통 계약: 타입·인터페이스·오류·수업 상수·필수 규칙 검사. 구현은 넣지 않는다 (계약 관리자 승인 필요)."""

import logging
import os
import sys


def setup_logging() -> None:
    """진입점(API·CLI·노트북)에서 한 번 호출한다."""
    for stream in (sys.stdout, sys.stderr):  # 한글 Windows 콘솔(cp949)에서 출력 오류 방지
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
