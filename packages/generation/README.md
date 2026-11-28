# generation — 3. 답변 생성 (+ 파인튜닝)

**범위**: 컨텍스트 조립, 프롬프트 템플릿, Endpoint 호출, SFT·DPO 노트북

**지켜야 할 약속 (계약)**: `common.interfaces.Generator` — build_messages, generate(question, passages, version), warmup
진입점: `src/generation/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/generation/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 할 일
- [ ] `src/generation/endpoint.py`: 튜터 Endpoint 호출 (파일 안의 요청 형식·오류 규칙)
- [ ] `src/generation/prompt.py`: 지시문 실험 (학습 후에 바꾸면 비교를 다시 돌려야 함)
- [ ] `src/generation/context.py`: 긴 지문 처리 등 컨텍스트 조립 개선
- [ ] `notebooks/sft_colab.ipynb` (루트 공용 폴더): Colab L4 에서 SFT → 저장 → 팀 브랜치 업로드 → 새 Colab 복원 확인
- [ ] (선택) `notebooks/dpo_colab.ipynb`

## 확인
```powershell
uv run pytest packages/generation          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
