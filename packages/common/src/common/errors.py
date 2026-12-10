"""팀 공통 예외. 실패는 이 예외로만 알린다.

금지: `except: pass`, 실패 시 빈 리스트·기본값으로 몰래 대체하기.
잡았다면 로그를 남기고 다시 올리거나, 서비스·평가에서 error_code 로 명시적으로 기록한다.
"""

from __future__ import annotations


class ProjectError(Exception):
    """모든 팀 예외의 부모. 직접 쓰지 않는다."""

    code = "internal"
    http_status = 500


class DataValidationError(ProjectError):
    """데이터 형식·개수·분할 규칙 위반."""

    code = "data_invalid"


class IndexNotReadyError(ProjectError):
    """검색할 코퍼스·인덱스가 준비되지 않음."""

    code = "index_not_ready"
    http_status = 503


class RetrievalError(ProjectError):
    """검색 실패 (빈 결과는 실패가 아니다)."""

    code = "retrieval_failed"
    http_status = 502


class InputTooLongError(ProjectError):
    """입력이 토큰 한도(constants.MAX_INPUT_TOKENS)를 넘는다."""

    code = "input_too_long"
    http_status = 400


class ModelConfigError(ProjectError):
    """Endpoint 주소·모델명·토큰 등 설정이 비어 있거나 잘못됨."""

    code = "model_config_missing"


class ModelNotReadyError(ProjectError):
    """Endpoint 가 깨어나는 중이거나(503/429) 팀 모델이 아직 배포되지 않음(409)."""

    code = "model_not_ready"
    http_status = 503


class ModelTimeoutError(ProjectError):
    """모델 응답 시간 초과."""

    code = "model_timeout"
    http_status = 504


class ModelCallError(ProjectError):
    """모델 호출 실패 (인증, 요청 형식, 서버 오류)."""

    code = "model_failed"
    http_status = 502


class OutputInvalidError(ProjectError):
    """모델 답변이 끝나지 않았거나(<think> 남음, 길이 초과) 비었음."""

    code = "output_invalid"
    http_status = 502
