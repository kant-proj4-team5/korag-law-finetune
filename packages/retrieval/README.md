# retrieval — 2. 검색

**범위**: 청크, 인덱스, 리트리버(BM25) + (벡터 검색, 리랭킹)

**지켜야 할 약속 (계약)**: `common.interfaces.Retriever` — retrieve(query, k), as_langchain(k)
진입점: `src/retrieval/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/retrieval/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 할 일
- [ ] `src/retrieval/bm25.py` 의 `BM25Retriever` 구현 (청크·한국어 토큰화·인덱스)
- [ ] 청크 크기와 `DEFAULT_TOP_K` 를 정할 때 지문 여러 개가 입력 1,792토큰 안에 들어가는지 생성 담당과 확인
- [x] (선택) 벡터 검색·리랭킹·검색 방식 비교. 근거 없음은 리랭커 점수 임계값(-4)으로 정한다
- [ ] 완성되면 `src/retrieval/__init__.py` 의 `create_retriever()` 를 바꾸기

## 검색 방식 (`RETRIEVAL_MODE`)
| 값 | 하는 일 | 필요한 것 |
|---|---|---|
| `bm25` (기본) | BM25 상위 20개로 지문 조립 | 없음 (CI · 목업과 같음) |
| `rerank` | BM25 상위 20개를 리랭커(`nlpai-lab/KURE-Reranker-nano`)로 다시 정렬 | torch · sentence-transformers |
| `hybrid` | BM25 상위 20개 + Qdrant 벡터 상위 10개(`nlpai-lab/KURE-v3`)를 리랭커로 정렬 | 위 둘 + qdrant-client |

- 리랭커를 쓰는 모드는 리랭커 점수 -4 미만 후보를 버리고, 남는 것이 없으면 빈 리스트(근거 없음)를 돌려준다.
- 토큰화(BM25): 어절 + 한글 2글자 조각 (`가동률` 과 `가동률은` 이 같은 조각으로 검색된다).
- Qdrant: `QDRANT_URL`(+ `QDRANT_API_KEY`)이 있으면 그 서버, 없으면 `ARTIFACTS_DIR/retrieval/qdrant` 로컬 폴더. 컬렉션 `korag_law_chunks`.
  payload 는 출처(`chunk_id · doc_id · source · page`) · 본문 `text` · 청크 파일 필드(`vector.PAYLOAD_FIELDS`)다.
  `split` · `metadata`(parquet) · `doc_type` 은 넣지 않는다. 검색은 `chunk_id` 만 읽는다.
  본문은 같고 payload 만 바뀌면 다시 임베딩하지 않고 payload 만 바꾼다.
  `.env` 가 hybrid 면 테스트는 `RETRIEVAL_MODE=bm25` 를 셸에서 주고 돌린다 (목업 코퍼스로 컬렉션을 덮어쓰지 않게).
- 색인은 커밋하지 않는다. 다시 만드는 법:
  1. 청크: `packages/retrieval/CLAUDE.md` 의 chunking.py 명령으로 `artifacts/retrieval/chunks_*.jsonl` 을 만든다.
  2. BM25: 서비스가 시작할 때 메모리에 만든다 (파일 없음).
  3. Qdrant: hybrid 모드로 시작하면 컬렉션의 (chunk_id, 본문 해시)를 지금 청크와 비교해 다르면 자동으로 다시 만든다
     (GPU 에서 청크 12,592개 약 3분). 같으면 그대로 쓴다.
- torch · sentence-transformers · qdrant-client 는 아직 이 패키지 `pyproject.toml` 에 없다 (`chore/` PR 로 추가 예정).
  지금은 `uv pip install` 로 설치하고 `uv run --no-sync` 로 실행한다.

## 확인
```powershell
uv run pytest packages/retrieval          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
