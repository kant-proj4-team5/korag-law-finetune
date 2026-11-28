"""서비스 모듈 테스트 (담당: 서비스). 자유롭게 추가한다."""

import pytest

from service import NoopTracer, create_tracer


def test_tracing_off_is_noop_with_warning(caplog):
    t = create_tracer(False)
    assert isinstance(t, NoopTracer) and t.enabled is False and t.current_trace_id() is None
    assert "꺼져" in caplog.text


def test_tracing_on_needs_implementation():
    with pytest.raises(NotImplementedError, match="TODO"):
        create_tracer(True)


# TODO(service): LangfuseTracer 테스트 (키가 없으면 시작 실패, 같은 trace 에 검색·생성 기록)
