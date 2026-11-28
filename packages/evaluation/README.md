# evaluation — 5. 평가

**범위**: 판정 기준, 평가 실행기, 비교표, 버전 선택

**지켜야 할 약속 (계약)**: `common.interfaces.Evaluator` — run(stage, version), make_sheet(stage), compare(stage)
진입점: `src/evaluation/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/evaluation/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 할 일
- [ ] `src/evaluation/criteria.py`: 판정 기준 2개 이상 (STEP 1 에서 원문을 읽고 정하기)
- [ ] `src/evaluation/evaluator.py`: 판정 집계(기준별 충족 수, 개선/유지/악화), 실패 건수 분모 포함, 끊겨도 이어서 실행, 판정 시트 보존
- [ ] 최종 평가 20문항 이상 직접 대조, 시연 버전 선택 근거 정리

## 확인
```powershell
uv run pytest packages/evaluation          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
