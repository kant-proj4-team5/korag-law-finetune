# 승규 님께: Docker 에서 하이브리드 검색을 쓰기 위한 수정 부탁

> 2026-12-04 덧붙임: 이 문서는 요청 당시의 안입니다. 실제 설정은 `docker-compose.yml` · `.env.example` 을 따릅니다. Qdrant 는 `docker compose --profile qdrant up` 일 때만 뜨고, 포트는 내 PC 에서만(`127.0.0.1` · `::1`) 열립니다.

안녕하세요, 검색 담당 최선영입니다.
팀에서 Qdrant 를 Docker 로 쓰기로 해서, 지금 Docker 구성에서 무엇이 막혀 있는지 하나씩 확인해 봤습니다.
`docker-compose.yml` · `.env.example` 은 승규 님 담당 파일이라 제가 직접 고치지 않고 정리해서 넘겨 드립니다.
바쁘실 텐데 아래 중 **2번만 승규 님 작업**이고, 1번은 제가 하겠습니다.

## 한눈에 보기

| 순서 | 할 일 | 파일 | 누가 |
|---|---|---|---|
| 1 | 검색 라이브러리 3개 추가 (torch · sentence-transformers · qdrant-client) | `packages/retrieval/pyproject.toml`, `uv.lock` | 최선영 (작은 `chore(retrieval)` PR) |
| 2 | Qdrant 서비스 추가, 검색 설정 칸 추가 | `docker-compose.yml`, `.env.example` | **승규 님** |
| 3 | 컨테이너에서 실제로 돌려 보고 속도 확인 | – | 같이 |

1번과 2번은 서로 기다리지 않아도 됩니다. 2번만 먼저 들어가도 지금 동작(기본 BM25)은 그대로입니다.

## 왜 지금 Docker 에서는 BM25 만 되나

Docker 이미지는 `uv.lock` 에 적힌 라이브러리만 설치하는데, 리랭커 · 벡터 검색에 필요한 세 개가 아직 없습니다.

| 라이브러리 | 쓰는 곳 | `uv.lock` |
|---|---|---|
| rank-bm25 · langchain-core | BM25 · 검색기 연결 | 있음 |
| torch | 리랭커 · 임베딩 실행 | 없음 |
| sentence-transformers | 리랭커 · 임베딩 모델 | 없음 |
| qdrant-client | 벡터 검색 | 없음 |

그래서 `Dockerfile` 은 고칠 필요가 없고, 제가 1번에서 라이브러리를 넣으면 이미지에 같이 설치됩니다.

## 2번: 승규 님께 부탁드리는 내용

### `docker-compose.yml`

`api` 에 `depends_on` 두 줄, 맨 아래에 `qdrant` 서비스와 볼륨을 추가합니다. 나머지는 그대로입니다. (제 PC 에서 `docker compose config --quiet` 로 문법 확인했습니다)

```yaml
services:
  api:
    build: .
    depends_on:
      - qdrant   # RETRIEVAL_VECTOR=true 일 때 api 가 쓰는 벡터 DB
    # ... 나머지는 그대로 ...

  qdrant:
    image: qdrant/qdrant:v1.20.2   # 지금 쓰는 Qdrant 와 같은 버전 (Windows · Mac 모두 됨)
    ports:
      - "127.0.0.1:${QDRANT_PORT:-6333}:6333"   # 비밀번호가 없어서 내 PC 에서만 열리게 함
    volumes:
      - qdrant_storage:/qdrant/storage   # Windows 폴더를 직접 연결하면 데이터가 깨질 수 있어 이름 있는 볼륨 사용

volumes:
  hf_cache:
  qdrant_storage:
```

### `.env.example`

`# --- 기타 ---` 바로 위에 넣습니다. 파일 규칙대로 값 뒤에 주석을 달지 않았고, 주소 · 키는 빈칸입니다.

```dotenv
# --- 검색 (검색 담당이 구현하는 검색기가 읽음, true / false) ---
# BM25 + 벡터(Qdrant). 비우면 BM25 만
RETRIEVAL_VECTOR=
# 리랭커: true = 리랭커로 순서 (시연 · 비교 · 평가) / false = BM25 · 벡터 순위를 RRF 로 섞기 (빠름, 시연에는 쓰지 않음)
RETRIEVAL_RERANK=
# 벡터를 켤 때 Qdrant 주소. docker compose 로 띄운 api 는 http://qdrant:6333, uv 로 직접 실행하면 http://localhost:6333. 비우면 artifacts/retrieval/qdrant 로컬 폴더
QDRANT_URL=
# 클라우드 Qdrant 를 쓸 때만 넣는다. 로컬 Docker Qdrant 는 비워 둔다
QDRANT_API_KEY=
# Qdrant 를 띄울 내 PC 포트 (기본 6333)
# QDRANT_PORT=
```

### 정해 주시면 좋은 것

- **늘 같이 띄울지, 필요할 때만 띄울지**: 위처럼 하면 CI 의 `docker` 검사도 qdrant 이미지를 받습니다. 원치 않으시면 `qdrant` 에 `profiles: ["qdrant"]` 를 달고 `depends_on` 을 빼서 `docker compose --profile qdrant up` 일 때만 뜨게 할 수 있습니다.
- **포트 6333** 을 그대로 써도 될지

## 미리 알려 드릴 점 (제가 챙기겠습니다)

- **torch 크기**: Linux 에서 torch 를 그냥 받으면 GPU 용(수 GB)이 설치됩니다. 1번에서 Docker 에는 CPU 용이 설치되도록 맞추겠습니다. 혹시 이 설정이 루트 `pyproject.toml` 에 들어가야 하면 그 부분만 따로 부탁드리겠습니다.
- **모델 내려받기**: 벡터 · 리랭커를 켜고 처음 뜰 때 임베딩 모델(KURE-v3)과 리랭커를 Hugging Face 에서 받습니다. 기존 `hf_cache` 볼륨에 저장되니 compose 를 더 고칠 필요는 없습니다.
- **Qdrant 는 처음엔 비어 있습니다**: 벡터를 켜고 처음 시작할 때 코드가 채우는데, CPU 에서는 오래 걸릴 수 있습니다. 제가 만든 벡터 스냅샷(약 100MB)을 따로 나눠 드릴 수도 있습니다. 데이터라 git 에는 올리지 않습니다.
- **Qdrant 에 들어가는 것**: 문서 청크의 벡터와 `chunk_id · doc_id · 파일명 · 쪽` 뿐입니다. 질문 · 답 · 평가 문서 정보는 넣지 않습니다 (규칙 3).
- **기본값은 그대로 BM25** 입니다. `.env` 에 `RETRIEVAL_VECTOR=true` · `RETRIEVAL_RERANK=true` 를 넣은 사람만 벡터 · 리랭커를 씁니다. `RETRIEVAL_RERANK=false` 로 리랭커만 끄면 빨라지지만 (CPU 질문당 2.1초 → 0.15초) 근거 쪽 포함이 떨어집니다 (dev 95.5% → 76.6%). 2026-12-09 결정으로 시연도 리랭커를 켭니다.
- **(2026-12-03 바뀜)** 예전 안의 `RETRIEVAL_MODE` (bm25 · rerank · hybrid) 는 없앴습니다. PR #29 의 `.env.example` 도 위 두 줄로 바꿔 주세요.

궁금하신 점이나 다르게 하고 싶으신 부분 있으면 편하게 말씀해 주세요. 감사합니다!
