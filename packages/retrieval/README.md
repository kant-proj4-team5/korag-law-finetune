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
- [ ] (선택) 벡터 검색·리랭킹·검색 방식 비교. 계약상 '근거가 없으면 빈 리스트'이므로 벡터 검색은 점수 임계값이 필요하다
- [ ] 완성되면 `src/retrieval/__init__.py` 의 `create_retriever()` 를 바꾸기

## 확인
```powershell
uv run pytest packages/retrieval          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
