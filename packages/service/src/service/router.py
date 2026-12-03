"""HTTP 경로 (계약): POST /query, GET /health. 응답 형식은 common.types.QueryResponse."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from common.constants import MAX_INPUT_TOKENS, MAX_TOTAL_TOKENS
from common.interfaces import QAService
from common.types import QueryRequest, QueryResponse

_ERRORS = {
    422: {"model": QueryResponse, "description": "입력 오류: 빈 질문·500자 초과·모르는 필드 (invalid_input)"},
    400: {"model": QueryResponse, "description": f"입력이 {MAX_INPUT_TOKENS:,}토큰 한도(입력+출력 {MAX_TOTAL_TOKENS:,})를 넘음 (input_too_long)"},
    500: {"model": QueryResponse, "description": "설정 누락·내부 오류"},
    502: {"model": QueryResponse, "description": "검색·모델 호출 실패, 답변 형식 오류"},
    503: {"model": QueryResponse, "description": "인덱스 미준비·Endpoint 준비 중·팀 모델 미배포"},
    504: {"model": QueryResponse, "description": "모델 응답 시간 초과"},
}


def create_router(qa: QAService, health_info: dict) -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    def health() -> dict:
        return {"status": "ok", **health_info}

    @router.post("/query", response_model=QueryResponse, responses=_ERRORS)
    def query(req: QueryRequest):
        resp, status = qa.answer(req)
        return JSONResponse(status_code=status, content=resp.model_dump())

    return router
