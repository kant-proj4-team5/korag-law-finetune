# syntax=docker/dockerfile:1

# API 실행·테스트용 팀 공용 이미지. uv workspace 전체(app/ + packages/*)를 uv.lock 그대로 한 환경에 설치한다.
# 로컬 uv 와 CI 도 같은 uv.lock 을 쓴다. 이 이미지는 거기에 파이썬 버전(3.11)과 OS(Linux)까지 같게 맞춘다.
# 개발용 도구(pytest, httpx)도 함께 설치한다: `docker compose run --rm api pytest` 가 CI 와 같은 환경에서 돈다.
# 새 패키지(packages/<이름>)를 추가하면 아래 1) 의존성 레이어에 pyproject.toml COPY 한 줄을 같이 추가한다.
ARG PYTHON_VERSION=3.11
FROM python:${PYTHON_VERSION}-slim-bookworm
# uv 는 공식 이미지에서 버전을 고정해 가져온다. 올리려면 이 숫자만 바꾼다
COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1

WORKDIR /app

# 1) 의존성 레이어: 선언 파일만 먼저 복사해, 소스만 바뀐 빌드는 설치를 캐시로 건너뛴다
COPY pyproject.toml uv.lock ./
COPY packages/common/pyproject.toml packages/common/pyproject.toml
COPY packages/data/pyproject.toml packages/data/pyproject.toml
COPY packages/retrieval/pyproject.toml packages/retrieval/pyproject.toml
COPY packages/generation/pyproject.toml packages/generation/pyproject.toml
COPY packages/service/pyproject.toml packages/service/pyproject.toml
COPY packages/evaluation/pyproject.toml packages/evaluation/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-workspace

# 2) 소스 복사 후 workspace 멤버 설치. 여기서는 --locked 라서 pyproject 와 uv.lock 이 어긋나면 빌드가 실패한다 (CI 와 같다)
COPY app ./app
COPY packages ./packages
COPY contracts ./contracts
COPY scripts ./scripts
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked

# (선택) 검색(임베딩 · 리랭커)을 NVIDIA GPU 로 돌릴 때만 torch 를 uv.lock 과 같은 버전의 CUDA 판으로 바꾼다.
# docker-compose.gpu.yml 이 TORCH_CUDA=cu128 을 넘긴다. 비어 있으면(기본 · CI) 아무것도 하지 않아 CPU 판 그대로다
ARG TORCH_CUDA=
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ -n "$TORCH_CUDA" ]; then \
      version="$(/app/.venv/bin/python -c 'from importlib.metadata import version; print(version("torch").split("+")[0])')" && \
      UV_HTTP_TIMEOUT=900 UV_CONCURRENT_DOWNLOADS=4 uv pip install --no-config --python /app/.venv/bin/python \
        --default-index https://pypi.org/simple --index "https://download.pytorch.org/whl/$TORCH_CUDA" \
        "torch==$version+$TORCH_CUDA"; \
    fi

# app/deliverables.py (check-deliverables 와 그 테스트)가 읽는다. 설치와 무관해서 설치 뒤에 둔다 (README 만 바뀌면 설치를 다시 하지 않는다)
COPY README.md ./README.md

ENV PATH="/app/.venv/bin:$PATH"

# root 가 아닌 사용자로 실행한다. /app 폴더 자체만 쓰기를 허용한다 (pytest 캐시, artifacts/ 생성용. 소스와 .venv 는 root 소유 그대로)
RUN useradd --create-home appuser && chown appuser /app
USER appuser
# Hub 에서 받는 토크나이저 캐시 위치. compose 가 여기에 볼륨을 붙인다
RUN mkdir -p /home/appuser/.cache/huggingface

EXPOSE 8000
CMD ["uvicorn", "app.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
