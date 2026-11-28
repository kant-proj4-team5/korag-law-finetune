"""FastAPI 앱 조립.  실행: uv run uvicorn app.api:create_app --factory --reload  → http://127.0.0.1:8000/docs"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from common import setup_logging
from common.types import QueryResponse
from service import create_router

from . import wiring

log = logging.getLogger(__name__)


def create_app(app_state: wiring.App | None = None) -> FastAPI:
    load_dotenv()
    setup_logging()
    a = app_state or wiring.build()
    if a.version == "mock":
        log.warning("MODEL_VERSION=mock: 실제 모델이 아닌 목업 답변입니다")

    @asynccontextmanager
    async def lifespan(_):
        yield
        a.tracer.flush()  # 종료 전에 남은 기록을 Langfuse 로 보낸다

    api = FastAPI(title="KoRAG 파인튜닝 RAG 서비스", lifespan=lifespan)
    api.include_router(create_router(a.qa, {"model_version": a.version, "tracing": a.tracer.enabled}))

    @api.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, exc: RequestValidationError):  # 입력 오류도 QueryResponse 형식 (422)
        body = QueryResponse(request_id="-", status="error", answer=f"입력을 확인하세요: {exc.errors()[0].get('msg', '')}",
                             error_code="invalid_input", model_version=a.version)
        return JSONResponse(status_code=422, content=body.model_dump())

    @api.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):  # 예상 못 한 예외도 같은 응답 형식 + traceback 로그
        log.exception("처리하지 못한 예외: %s %s", request.method, request.url.path)
        body = QueryResponse(request_id="-", status="error", answer="내부 오류가 발생했습니다.", error_code="internal",
                             model_version=a.version)
        return JSONResponse(status_code=500, content=body.model_dump())

    return api
