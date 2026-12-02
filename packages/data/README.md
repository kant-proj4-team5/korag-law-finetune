# data — 1. 데이터 파이프라인

**범위**: 다운로드, PDF 추출, 정제, 문서 단위 분할, 검색 코퍼스, 선호쌍 3쌍 이상 작성

**지켜야 할 약속 (계약)**: `common.interfaces.DataProvider` — prepare, load_corpus, load_items, load_eval_items, gold_passages, load_preference_pairs
진입점: `src/data/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/data/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 할 일
- [x] 원본 내려받기 · PDF 꺼내기 · 골든데이터셋 변환 · 문서 목록: `src/data/convert_sources_pdfs.py` (사용법은 `src/data/README.md`)
- [ ] 정제 · 필터 · 문서 단위 분할(train/dev/final) 후 코퍼스 · 문항 저장 (`prepare`)
- [ ] `src/data/korag.py` 의 `KoRAGDataProvider` 구현 (파일 안 '튜터 데이터 가이드에서 확인할 점' 참고)
- [ ] `preference_pairs.jsonl` 에 학습 문서 원문으로 선호쌍 3쌍 이상 작성 (형식: `preference_pairs.example.jsonl`, 가상 예시)
- [ ] 평가 문항(dev·final)을 학습 전에 고정하고, 분할·필터 결과와 버린 문항 이유를 남기기
- [ ] 완성되면 `src/data/__init__.py` 의 `create_data_provider()` 가 `KoRAGDataProvider()` 를 돌려주게 바꾸기

## 확인
```powershell
uv run pytest packages/data          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
