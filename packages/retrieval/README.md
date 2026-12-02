# retrieval — 2. 검색

**범위**: 청크, 인덱스, 리트리버(BM25) + (벡터 검색, 리랭킹)

**지켜야 할 약속 (계약)**: `common.interfaces.Retriever` — retrieve(query, k), as_langchain(k)
진입점: `src/retrieval/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/retrieval/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 검색 방식 (2026-12-03)
질문 → BM25 후보 상위 20개 → 리랭커 `nlpai-lab/KURE-Reranker-nano` 로 다시 정렬 → 리랭커 점수 -4 미만 후보 버림(남는 게 없으면 빈 리스트 = 근거 없음) → 같은 조 · 사례 조각 합치기 · 지문 예산 가드(1,200토큰) → 상위 k=3(`DEFAULT_TOP_K`).
- 한국어 토큰화: 어절 + 한글 2글자 조각(예: '가동률' 과 '가동률은' 이 같은 조각으로 검색됨). BM25 는 `rank_bm25` 의 BM25Plus(delta=0).
- 색인 본문: 청크의 검색 머리말(문서명 · 조 번호 · 조 제목 / 안건번호 · 질의제목) + 관계법령 설명 + 본문. 문서 정보(`doc_type` · `metadata`)는 색인하지 않고 지문에 옮기기만 한다.
- 리랭커는 환경변수 `RETRIEVAL_RERANK=1` 일 때만 켜진다. 기본은 끔(BM25 단독, 근거 없음 기준도 없음).
- 왜 이렇게 정했는지 · 비교 수치: [`docs/retrieval_rag_results.md`](../../docs/retrieval_rag_results.md). 구현 규칙: 이 폴더 `CLAUDE.md`.

## 색인 다시 만들기
색인 파일은 따로 저장하지 않는다. `create_retriever(corpus)` 가 시작할 때 `ARTIFACTS_DIR/retrieval/` 의 청크 파일로 메모리에 BM25 색인을 만든다. 청크 파일이 없는 문서는 페이지를 500자 조각으로 나눠 색인하므로(결과가 실험과 달라짐) 먼저 청크를 만든다.
```powershell
# 1) 청크 파일 만들기 (artifacts/retrieval/chunks_*.jsonl, validation.json)
uv run python packages/retrieval/src/retrieval/chunking.py --pdf-dir packages/data/raw/pdf --manifest artifacts/processed/law_doc_manifest.jsonl --out artifacts/retrieval --tokenizer-json <Qwen3-14B tokenizer.json 경로>
```
리랭커를 켜려면 torch · sentence-transformers 가 필요하다. 아직 이 패키지 `pyproject.toml` 에 없어서 로컬에서만 `uv pip` 로 설치해 쓴다. 이때 `uv sync` 를 하면 지워지므로 `uv run --no-sync` 로 실행한다 (의존성 추가 PR 예정).
```powershell
$env:RETRIEVAL_RERANK = "1"   # 같은 창에서 app 을 uv run --no-sync 로 실행하면 리랭커가 켜진다
```
테스트(`tests/test_rerank.py`)는 가짜 리랭커를 써서 torch 없이 돈다.

## 할 일
- [x] `src/retrieval/bm25.py` 의 `BM25Retriever` 구현 (청크·한국어 토큰화·인덱스)
- [ ] 청크 크기와 `DEFAULT_TOP_K` 를 정할 때 지문 여러 개가 입력 1,792토큰 안에 들어가는지 생성 담당과 확인 — 검색 쪽 측정은 끝남(k=3 · 가드 1,200토큰, 2,324문항 중 1,792 초과 0, 실제 입력 최대 1,389). 생성 담당 확인은 아직
- [x] (선택) 벡터 검색·리랭킹·검색 방식 비교. 리랭커 채택 · 벡터 제외, 근거 없음 점수 기준 -4
- [x] 완성되면 `src/retrieval/__init__.py` 의 `create_retriever()` 를 바꾸기
- [ ] torch · sentence-transformers 를 이 패키지 `pyproject.toml` 에 넣는 `chore/` PR (Windows GPU 는 PyTorch CUDA 인덱스)
- [ ] app · `.env.example` 담당께 `RETRIEVAL_RERANK=1` 요청, 서비스 담당께 Langfuse 에 `metadata.parquet` 이 남을 수 있음 알림
- [ ] 생성 담당께 답 잘림(256토큰) 측정값 전달
- [ ] 개선 후보: 짧은 조는 항 하나만 맞아도 조 전체 넣기 (dev 로 재 본 뒤 결정)

## 확인
```powershell
uv run pytest packages/retrieval          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
