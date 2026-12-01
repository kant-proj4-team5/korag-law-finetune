# PR 텍스트 (convert_sources_pdfs.py 수정)

> 이 파일은 artifacts/ 에 있고, artifacts/ 는 이제 팀이 파일을 올려서 관리하는 폴더다 (.gitignore 에서 제외 해제, PR #14). 이 파일도 커밋해서 올린다.
> 단, PDF · parquet 같은 큰 원본은 올리지 않는다 (규칙 7). 아래 "제목"과 "본문"만 복사해 PR 에 붙여 넣는다.
> 만든 근거: CLAUDE.md "PR 작성" 절, `.github/pull_request_template.md`, `.github/scripts/pr_lint.py`.

## PR 화면에서 할 것

- Base: `dev` ← Compare: `_leejeongwon_init` (pr-lint 허용 조합. 브랜치 이름은 검사하지 않는다)
- Reviewers: 팀원 1명을 지정한다. `docs/` 는 공용 경로라 CODEOWNERS 가 전원에게 리뷰를 요청하고, 작성자 외 1명이 승인한 뒤 요청받은 리뷰어가 squash 머지한다.
- 올린 뒤 체크 3개(pr-lint, import-lint, test)가 통과하는지 본다. 새로 push 하면 승인이 취소된다.
- **Files changed 가 3개**(`convert_sources_pdfs.py`, `README.md`, `law_doc_manifest.jsonl`)인지 확인한다.
  Commits 탭에 이미 머지된 옛 커밋이 여러 개 보일 수 있다. 로컬 `dev` 가 스쿼시 이전 커밋을 갖고 있어서(Sourcetree 의 17↑)이고, Files changed 가 3개면 문제없다. squash 머지로 한 커밋이 된다.
  너무 지저분하면 `origin/dev` 에서 새 브랜치를 따서 이 커밋(87b97da)만 cherry-pick 한다.
- "에이전트 사용" 체크는 **작성자가 diff 를 모두 읽었다**는 뜻이다. 읽기 전이면 체크를 빼고 읽은 뒤 올린다.

## 올리기 전에 하면 좋은 것 (선택)

`uv run python docs/origin/codes/convert_sources_pdfs.py` → `1`(qa) 을 한 번 돌린다. 지금 `law_qa_pdf_check.json` 은 새 스크립트로 만든 결과가 아니다(`split_mismatch_files` 키가 없다).
결과가 `문제 없음: 모든 source 의 PDF 가 같은 분할 폴더에 있습니다.` 로 나오면 바뀐 `law_qa_pdf_check.json` 을 이 브랜치에 커밋하고, 본문 "실행한 검사"의 마지막 줄을 아래 문장으로 바꾼다.

> 4번(분할 확인)은 실제 데이터로 `1. qa` 를 실행해 확인했다: 문항 2,611개 중 2,611개, 파일 103개 중 103개 확인완료, 분할 불일치 0개, 양쪽 폴더 중복 0개.

(실제로 나온 숫자가 다르면 그 숫자로 쓴다.)

---

## 제목

```
fix(data): convert_sources_pdfs.py 의 경로·매니페스트 갱신·qa 분할 검사를 고치고 doc_type 을 표지 기준으로 정한다
```

## 본문

===== 본문 시작 (이 줄 아래부터) =====

## 변경 요약
`docs/origin/codes/convert_sources_pdfs.py`(law PDF 추출 · 골든데이터셋 변환 스크립트)를 고치고, 바뀐 동작에 맞춰 README 와 `law_doc_manifest.jsonl` 을 갱신한다.

1. **파일 경로**: 개인 PC 의 절대경로를 쓰던 `BASE` 를 스크립트 위치(`Path(__file__)`) 기준으로 바꿨다. 다른 팀원 컴퓨터, 어느 폴더에서 실행해도 `docs/origin`(원본)과 `docs/processed`(결과)를 찾는다.
2. **버그 수정**: 예전 `d_xxxx.pdf` 이름을 새 이름으로 바꾸기만 한 경우 매니페스트를 다시 만들지 않아 `pdf_path` 가 옛 이름으로 남던 문제. 이제 실행할 때마다 새로 계산해 기존과 다를 때만 다시 만들고(기존 파일은 날짜를 붙여 보관), 같으면 그대로 둔다.
3. **주석**: 파일명(`11_…` → `convert_sources_pdfs.py`), 실행 방법, 바뀐 동작 설명을 실제와 맞췄다. README 의 `id` 설명도 바로잡았다(train/val 사이에 `id` 가 겹치지 않는다).
4. **PDF 와 qa 분할**: train 문항의 PDF 는 `pdfs/train`, val 문항의 PDF 는 `pdfs/val` 에 있어야 확인완료로 센다. 다른 분할 폴더에 있으면 "분할 불일치", 같은 이름이 양쪽 폴더에 있으면 따로 알린다 (`law_qa_pdf_check.json` 의 summary 에 `split_mismatch_files`, `pdf_in_both_folders` 추가).
5. **`doc_type` 변경**: 파일명 끝 글자 규칙은 `…법률` 16개와 `…징계령`·`…규정` 같은 대통령령 5개를 `기타` 로 잘못 분류했다. 법령 PDF 표지(앞 3쪽)의 `[기획재정부령 제1041호, …]` 표기에서 공식 법령 구분을 읽어 `법률` / `대통령령` / `부령` / `대법원규칙`(사례집은 `사례집`)으로 정한다. 표지에서 못 읽으면 파일명 끝 글자로 정하고, 실행 요약에 그 개수를 보여 준다.

## 대상 모듈
- [x] data (데이터 파이프라인)
- [ ] retrieval (검색)
- [ ] generation (답변 생성)
- [ ] service (백엔드 서비스)
- [ ] evaluation (평가)
- [ ] common / app (계약 · 조립)
- [ ] 문서 · 노트북 · CI

## 계약 영향
없음. `packages/common` 은 바꾸지 않았다.

## 실행한 검사
- [ ] 모듈 테스트 `uv run pytest packages/<모듈>`
- [ ] 조립 테스트 `uv run pytest app` (common·app 변경 시)
- [ ] (경계 확인) `python .github/scripts/import_lint.py`

`packages/` 와 `app/` 은 바꾸지 않아 위 검사는 로컬에서 돌리지 않았고, CI(pr-lint, import-lint, test)로 확인한다.

스크립트 결과 확인:
- 수정한 스크립트로 다시 만든 `docs/processed/law_doc_manifest.jsonl`(104줄)의 문서 유형은 법률 39 / 대통령령 36 / 부령 27 / 대법원규칙 1 / 사례집 1 이다. 값이 달라진 것은 `doc_type` 80개뿐이고 `sha256`·`pdf_bytes`·`pdf_path`·`n_pages` 는 그대로다.
  (시행령 31 → 대통령령, 시행규칙 21 → 부령, 규칙 7 → 부령 6 + 대법원규칙 1, 기타 21 → 법률 16 + 대통령령 5)
- 4번(분할 확인)은 실제 데이터로는 아직 실행하지 않았다.

## 검토자가 볼 곳
- 먼저 볼 파일: `docs/origin/codes/convert_sources_pdfs.py`. `law_doc_manifest.jsonl` 은 스크립트로 다시 만든 파일이라 `doc_type` 열만 보면 된다. PDF 는 올리지 않고, 이 PR 에서 커밋하는 데이터 관련 파일은 이 메타데이터 하나다.
- 판단이 필요한 결정: `doc_type` 라벨을 공식 용어로 바꿔서 이전의 `시행령`·`시행규칙`·`규칙`·`기타` 라벨이 사라진다. `packages/common`·`data`·`retrieval` 의 코드(`types.py`, `korag.py`, `bm25.py`)에는 `doc_type` 을 읽는 곳이 없다. 다른 브랜치(청킹 결과 등)가 매니페스트의 `doc_type` 을 쓴다면 새 라벨 기준으로 맞춰야 한다. 라벨 이름은 스크립트 위쪽 `KIND_LABEL` 에서 바꾼다.
- 리뷰어가 해 볼 것: `uv run python docs/origin/codes/convert_sources_pdfs.py` 에서 `1`(qa) 을 실행해 "문제 없음: 모든 source 의 PDF 가 같은 분할 폴더에 있습니다." 가 나오는지, `2`(sources) → `1` → `s` 에서 "문서 유형" 줄이 위 숫자와 같은지 확인한다.
- 알려진 한계: 표지에서 법령 구분을 못 읽었을 때 쓰는 파일명 규칙은 법원감사규칙 같은 대법원규칙을 부령으로 잘못 정할 수 있다. 현재 104문서는 모두 표지에서 읽혔지만, 새 문서가 생기면 실행 요약의 "표지에서 법령 구분을 읽지 못해 파일명으로 정한 문서" 줄을 확인한다.

## 에이전트 사용
- [x] Claude Code 등 에이전트가 코드를 작성했다 (작성자가 diff 를 모두 읽었다)

===== 본문 끝 (이 줄 위까지) =====
