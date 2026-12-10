# generation — 3. 답변 생성 (+ 파인튜닝)

**범위**: 컨텍스트 조립, 프롬프트 템플릿, Endpoint 호출, SFT·DPO 노트북

**지켜야 할 약속 (계약)**: `common.interfaces.Generator` — build_messages, generate(question, passages, version), warmup
진입점: `src/generation/__init__.py` 의 `create_*()` (app/ 만 부름). 형식·규칙은 `packages/common` 과 `contracts/contract.json`.

## 자유롭게 바꿔도 되는 것
**예외 (계약)**: `src/generation/__init__.py` 의 `create_*()` 시그니처, 이 패키지가 지키는 `common.interfaces` 의 약속. 바꾸면 `contracts/contract.json` 이 달라져 계약 변경 PR 이 필요하다 (계약만 담은 작은 PR, `common` · `app` 담당 승인. 브랜치 접두어는 CLAUDE.md 규칙대로 `feat/` 등).

그 밖에 이 패키지 안의 모든 것: 구현 파일, 새 파일, 설정 값, 테스트(`tests/`), 이 문서. 라이브러리 추가는 이 패키지 `pyproject.toml` 에 넣고 `chore/` 작은 PR 로.

## 할 일
- [ ] `src/generation/endpoint.py`: 튜터 Endpoint 호출 (파일 안의 요청 형식·오류 규칙)
- [x] `src/generation/prompt.py` 프롬프트 A (지정 원문, 검색 없음): `GOLD_SYSTEM_PROMPT`. 부르는 쪽이 `gold=True` 를 넘길 때만 쓴다 (`build_messages` · `generate`)
- [x] `src/generation/prompt.py` 프롬프트 B (검색 지문): `SEARCH_SYSTEM_PROMPT`. 기본값(`gold=False`): 검색 지문과 SFT 의 gold_chunks(점수·순위가 비어 있어도). A·B 문구는 새 한도(3,072)에서 세 라운드 튜닝 후 지금 문구로 확정 — `docs/prompt_tuning_ab.md` (학습 후에 바꾸면 비교를 다시 돌려야 함)
- [x] `src/generation/context.py` 지정 원문 자르기: 입력 한도(`MAX_INPUT_TOKENS`, 2,560토큰)를 넘으면 질문과 가장 많이 겹치는 연속된 줄 구간만 남기고 `…(중략)…` 표시, `truncated_passages` 에 기록
- [ ] `src/generation/context.py` 검색 지문: 마지막 지문 자르기 등

## 지정 원문 지문 형식 (data 의 gold_passages 와 맞춘 약속)
- 쪽마다 `Passage` 하나, `pages` 순서대로. `score` · `rank` 는 `None`. 프롬프트 A 는 이 값이 아니라 `gold=True` 인자로 고른다 (2026-12-07, gold_chunks 도 순위가 비어 A 로 잘못 가던 문제)
- `chunk_id` 는 쪽 단위 id `gold:{doc_id}:p{쪽 세 자리}` (예: `gold:d_243dd681:p022`). 검색 청크 id(`d_…#0005`)와 구분하려고 `gold:` 로 시작한다. `gold=False` 에 이 id 가 오면 `ValueError` (A 로 보내야 할 쪽을 B 로 보내는 실수 방지)
- 참고 답변(`answer`)은 지문에 넣지 않는다
- [ ] `notebooks/sft_colab.ipynb` (루트 공용 폴더): Colab L4 에서 SFT → 저장 → 팀 브랜치 업로드 → 새 Colab 복원 확인
- [ ] (선택) `notebooks/dpo_colab.ipynb`

## 확인
```powershell
uv run pytest packages/generation          # 이 모듈 테스트
uv run pytest app                   # 계약 적합성·전체 흐름 (머지 전에 꼭)
```
