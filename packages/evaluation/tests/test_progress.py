"""터미널 출력: 진행도 로그, HTTP 요청 줄은 200 이 아닐 때만."""

import logging

from evaluation.progress import HTTP_LOGGERS, Progress, configure_logging


def test_http_request_lines_are_logged_only_when_not_ok(caplog, monkeypatch):
    for name in HTTP_LOGGERS:  # 붙인 필터가 다른 테스트에 남지 않게 테스트가 끝나면 되돌린다
        monkeypatch.setattr(logging.getLogger(name), "filters", [])
    configure_logging()
    request = 'HTTP Request: %s %s "%s %d %s"'
    for name in HTTP_LOGGERS:
        # common.setup_logging 이 httpx 를 WARNING 으로 올려 두므로 (다른 테스트가 부른다) 로거마다 레벨을 정한다
        with caplog.at_level(logging.INFO, logger=name):
            logging.getLogger(name).info(request, "POST", "https://api", "HTTP/1.1", 200, "OK")
            logging.getLogger(name).info(request, "POST", "https://api", "HTTP/1.1", 429, "Too Many Requests")
    with caplog.at_level(logging.INFO, logger="httpx2"):
        logging.getLogger("httpx2").info("다른 줄은 그대로")
    assert [r.getMessage() for r in caplog.records] == [
        'HTTP Request: POST https://api "HTTP/1.1 429 Too Many Requests"',
        'HTTP Request: POST https://api "HTTP/1.1 429 Too Many Requests"',
        "다른 줄은 그대로",
    ]


def test_progress_logs_every_step_and_the_last_one(caplog):
    with caplog.at_level(logging.INFO, logger="evaluation.progress"):
        progress = Progress("채점", 45)  # 3건마다 한 줄 + 마지막
        for _ in range(45):
            progress.tick()
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0] == "채점: 45건 시작"
    assert lines[1].startswith("채점 3/45 (6%)") and lines[-1].startswith("채점 45/45 (100%)")
    assert len(lines) == 1 + 15
