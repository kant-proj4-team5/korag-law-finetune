# retrieval — 2. 검색

**범위**: 청크, 인덱스, 리트리버(BM25) + (벡터 검색, 리랭킹)

**지켜야 할 약속 (계약)**: `common.interfaces.Retriever` — retrieve(query, k), as_langchain(k)
진입점: `src/retrieval/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/retrieval/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 할 일
- [x] `src/retrieval/bm25.py` 의 `BM25Retriever` 구현 (청크·한국어 토큰화·인덱스)
- [x] 청크 크기와 `DEFAULT_TOP_K` 를 정할 때 지문 여러 개가 입력 2,560토큰(`common.constants.MAX_INPUT_TOKENS`) 안에 들어가는지 생성 담당과 확인 (k=3, 지문 예산 `PASSAGE_BUDGET` 1,600토큰, #59)
- [x] (선택) 벡터 검색·리랭킹·검색 방식 비교. 근거 없음은 리랭커 점수 임계값(-4)으로 정한다
- [x] 완성되면 `src/retrieval/__init__.py` 의 `create_retriever()` 를 바꾸기

## 검색 옵션 (`.env`, true / false)
```
RETRIEVAL_VECTOR=true   # BM25 + 벡터(Qdrant). 비우면 BM25 만 (CI · 목업 기본)
RETRIEVAL_RERANK=true   # true = 리랭커로 순서 (시연 · 비교 · 평가) / false = RRF 로 섞기 (빠름, 시연에는 쓰지 않음)
```
| `RETRIEVAL_VECTOR` | `RETRIEVAL_RERANK` | 후보 → 순서 | dev 근거 쪽 포함 | 질문당 (GPU / CPU) | 필요한 것 |
|---|---|---|---|---|---|
| true | true | BM25 30 + 벡터 10 → 리랭커 (12-03 측정은 BM25 20) | 147/154 (95.5%) | 0.23초 / 2.1초 | torch · sentence-transformers · qdrant-client |
| true | false | BM25 20 + 벡터 10 → RRF 1:1 | 118/154 (76.6%) | 0.09초 / 0.15초 | 위와 같음 |
| false (기본) | false (기본) | BM25 20 | 134/154 (87.0%) | 0.07초 / 0.07초 | 없음 |
| false | true | BM25 30 → 리랭커 | (2026-12-03 이 표에서는 안 잼) | | torch · sentence-transformers |

- 리랭커를 켜면 BM25 후보는 30개(`bm25.RERANK_CANDIDATES`, 2026-12-07 #72), 끄면 20개(`bm25.CANDIDATES`)다. 표의 수치는 그 전에 잰 값이다.
- 2026-12-03 dev 154문항, k=3, 서비스 기본값. CPU 시간은 dev 앞 20문항으로 잼 (`artifacts/retrieval_experiments/rerank_option_test.py`, 커밋 안 함).
- 리랭커를 끄면 RRF 로 섞는다: 점수 = BM25 비율 / (60 + BM25 순위) + 벡터 비율 / (60 + 벡터 순위). 비율은 `bm25.RRF_WEIGHTS` (지금 1:1, 나중에 조절).
- 리랭커를 켜면 리랭커 점수 -4 미만 후보를 버리고, 남는 것이 없으면 빈 리스트(근거 없음)를 돌려준다. 끄면 이 기준이 없다.
- 예전 `RETRIEVAL_MODE` 가 `.env` 에 남아 있으면: `bm25` 는 기본과 같아 경고만 하고 돈다(지금 `.env.example` 에는 없다). `rerank` · `hybrid` 는 조용히 BM25 로 돌지 않게 시작할 때 바꾸라고 오류를 낸다.
- 토큰화(BM25): 어절 + 한글 2글자 조각 (`가동률` 과 `가동률은` 이 같은 조각으로 검색된다).
- Qdrant: `QDRANT_URL`(+ `QDRANT_API_KEY`)이 있으면 그 서버, 없으면 `ARTIFACTS_DIR/retrieval/qdrant` 로컬 폴더. 컬렉션 `korag_law_chunks`.
  payload 는 출처(`chunk_id · doc_id · source · page`) · 본문 `text` · 청크 파일 필드(`vector.PAYLOAD_FIELDS`)다.
  `split` · `metadata`(parquet) · `doc_type` 은 넣지 않는다. 검색은 `chunk_id` 만 읽는다.
  본문은 같고 payload 만 바뀌면 다시 임베딩하지 않고 payload 만 바꾼다.
  `.env` 에 벡터를 켰으면 테스트는 셸에서 `RETRIEVAL_VECTOR=false` 를 주고 돌린다 (목업 코퍼스로 컬렉션을 덮어쓰지 않게).
- 색인은 커밋하지 않는다. 다시 만드는 법:
  1. 청크: `packages/retrieval/CLAUDE.md` 의 chunking.py 명령으로 `artifacts/retrieval/chunks_*.jsonl` 을 만든다.
  2. BM25: 서비스가 시작할 때 메모리에 만든다 (파일 없음).
  3. Qdrant: 벡터를 켜고 시작하면 컬렉션의 (chunk_id, 본문 해시)를 지금 청크와 비교해 다르면 자동으로 다시 만든다
     (GPU 에서 청크 12,916개 약 3분). 같으면 그대로 쓴다.
- 지문의 쪽: `page` 는 첫 쪽, `pages` 는 걸친 쪽 전부다 (#42 계약). 합친 지문은 모든 조각의 쪽을 모은다.
- torch · sentence-transformers · qdrant-client 는 이 패키지 `pyproject.toml` 에 있어 `uv sync` 로 깔린다 (#32).
  GPU 판 torch 를 직접 깔아 쓰는 PC 는 `uv sync` 가 PyPI 판으로 바꾸므로 `uv run --no-sync` 로 실행한다.
  Docker 에서 검색을 GPU 로 돌리려면 `docker-compose.gpu.yml` 을 덧씌운다 (루트 README, #76).
- LangChain 연결: `as_langchain(k)` 가 LangChain 검색기(`langchain_adapter.py`)를 돌려주고, 서비스가 이것으로 검색한다. `Document.metadata` 에 지문(`Passage`) 필드가 그대로 들어 있다.

## 확인
```powershell
uv run pytest packages/retrieval          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
