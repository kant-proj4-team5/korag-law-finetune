# PR 텍스트 (convert_sources_pdfs.py 옵션 실행 · metadata · sources)

> 이 파일은 artifacts/ 에 있고, artifacts/ 는 팀이 파일을 올려서 관리하는 폴더다 (PR #14). 이 파일도 커밋해서 올린다.
> 단, PDF · parquet 같은 큰 원본은 올리지 않는다 (규칙 7). 아래 "제목"과 "본문"만 복사해 PR 에 붙여 넣는다.
> 만든 근거: CLAUDE.md "PR 작성" 절, `.github/pull_request_template.md`, `.github/scripts/pr_lint.py`.
> 이전 PR(경로·매니페스트 갱신·doc_type)은 이미 머지됐다. 이 문서는 그 뒤의 변경을 다룬다.

## PR 화면에서 할 것

- Base: `dev` ← Compare: 본인 작업 브랜치 (pr-lint 허용 조합. 브랜치 이름은 검사하지 않는다)
- Reviewers: 팀원 1명을 지정한다. 작성자 외 1명이 승인한 뒤 요청받은 리뷰어가 squash 머지한다.
- 올린 뒤 체크 3개(pr-lint, import-lint, test)가 통과하는지 본다. 새로 push 하면 승인이 취소된다.
- **Files changed** 에 아래 파일만 있는지 확인한다.
  - `packages/data/src/data/convert_sources_pdfs.py`
  - `packages/data/src/data/README.md`
  - `packages/data/README.md` (고쳤다면)
  - `artifacts/processed/README.md` (새 파일)
  - `artifacts/processed/law_doc_manifest.jsonl` (`metadata` 가 들어간 새 본)
  - `artifacts/processed/sources_law_pdfs.json`, `law_qa_pdf_check.json` (다시 만들었다면)
  - `artifacts/pr_text_convert_sources_pdfs.md` (이 파일)
  - `_날짜시간` 이 붙은 보관본(예: `law_doc_manifest_2026….jsonl`)은 올리지 않는다.
- "에이전트 사용" 체크는 **작성자가 diff 를 모두 읽었다**는 뜻이다. 읽기 전이면 체크를 빼고 읽은 뒤 올린다.

## 올리기 전에 할 것

로컬에서 `--all` 을 한 번 돌려 결과 파일을 새 형식으로 만든 뒤 커밋한다. (지금 `artifacts/processed` 의 세 파일은 예전 형식이다.)

```powershell
uv run python packages\data\src\data\convert_sources_pdfs.py --all
```

실행 요약에서 아래를 확인하고, 본문 "실행한 검사"의 숫자가 다르면 실제 숫자로 고친다.
- `PDF 확인: 문항 2611개 중 2611개 확인완료 / 파일 103개 중 103개 확인완료`
- `문제 없음: 모든 source 의 PDF 가 같은 분할 폴더에 있습니다.`

---

## 제목

```
feat(data): convert_sources_pdfs.py 를 --all/--qa/--pdf 옵션으로 실행하고 매니페스트 metadata·골든데이터셋 sources 를 추가한다
```

## 본문

===== 본문 시작 (이 줄 아래부터) =====

## 변경 요약
`packages/data/src/data/convert_sources_pdfs.py`(law PDF 추출 · 골든데이터셋 변환 스크립트)의 실행 방식을 바꾸고, 결과 파일에 출처 정보를 더한다. 설명 문서도 함께 만든다.

1. **옵션 실행**: 텍스트 메뉴를 없애고 `--all` / `--qa` / `--pdf` 옵션으로 실행한다. 옵션 없이 실행하면 사용법만 나온다.
   - `--all`: sources(PDF · 결과 json · 문서 목록) → qa(골든데이터셋 · PDF 확인) 순서로 전부 다시 만든다. 있는 PDF · 골든데이터셋도 덮어쓴다.
   - `--qa`: 골든데이터셋만. 새로 만든 내용이 기존 jsonl 과 같으면 그대로 두고, 다르면 기존 파일을 지우고 새로 만든다. 결과 json 은 기존 파일에 `_날짜시간` 을 붙여 보관한다.
   - `--pdf`: PDF 파일명만 확인해서 없으면 만들고 있으면 넘어간다(내용은 비교하지 않는다). 결과 json · 문서 목록은 만든다.
   - 덮어쓸지 묻던 `y/s/n` 질문은 없앴다. `--all` 은 덮어쓰고 `--pdf` 는 건너뛴다.
2. **매니페스트 `metadata`**: `law_doc_manifest.jsonl` 에 `metadata` 키를 추가했다.
   - `metadata.parquet`: 어느 parquet 에서 나왔는지 (`repo`, `file`, `file_size`, `file_rows`, `row_index`, `category`).
   - `metadata.pdf`: PDF 안에 적힌 정보 (`producer`, `creator`, `creation_date`, `mod_date`). 저작권·라이선스 항목은 PDF 안에 없다(104개 전수 확인).
3. **골든데이터셋 `sources`**: 근거 문서가 여러 개, 문서마다 쪽이 여러 개일 수 있는 형식 `sources: [{doc_id, doc, pages}]` 로 바꿨다. 중복이라 최상위 `source`, `pages` 는 없앴다. 공통 계약(`QAItem`)은 담당자가 `sources` 형식으로 바꾸기로 했다. 지금 데이터는 전부 문서 1개라 원소가 1개다.
4. **설명 문서**: `packages/data/src/data/README.md` 에 옵션별 실행 방법, 생성 파일의 경로·이름·설명, 키 설명을 적었다. `artifacts/processed/README.md` 를 새로 만들어 이 폴더의 파일 설명과 키 설명을 적었다(중복되는 키 설명은 위 README 를 참고하도록 했다).

## 결과 파일이 어디에 어떻게 만들어지나
모두 프로젝트 루트에서 `uv run python packages\data\src\data\convert_sources_pdfs.py <옵션>` 으로 만든다.

| 만드는 파일 | 경로 | 옵션 |
|---|---|---|
| law PDF 104개 | `packages\data\raw\pdf\train\`, `dev\`, `val\` (train 67 / dev 17 / val 20) | `--all`, `--pdf` |
| `sources_law_pdfs.json` | `artifacts\processed\` | `--all`, `--pdf` |
| `law_doc_manifest.jsonl` | `artifacts\processed\` | `--all`, `--pdf` |
| `law_golden_dataset_train.jsonl`, `law_golden_dataset_dev.jsonl`, `law_golden_dataset_val.jsonl` | `packages\data\raw\qa\train\`, `dev\`, `val\` | `--all`, `--qa` |
| `law_qa_pdf_check.json` | `artifacts\processed\` | `--all`, `--qa` |

원본 parquet 이 `packages\data\raw\` 에 없으면 실행할 때 허깅페이스(`LDCC/korag`)에서 받는다. 각 파일의 키 설명은 `packages/data/src/data/README.md`, `artifacts/processed/README.md` 를 본다.

## 대상 모듈
- [x] data (데이터 파이프라인)
- [ ] retrieval (검색)
- [ ] generation (답변 생성)
- [ ] service (백엔드 서비스)
- [ ] evaluation (평가)
- [ ] common / app (계약 · 조립)
- [x] 문서 · 노트북 · CI

## 계약 영향
없음. `packages/common` 은 바꾸지 않았다. 다만 골든데이터셋에서 `source`, `pages` 를 없애고 `sources` 만 두므로 `QAItem` 변경이 필요하다(담당자가 반영 예정, 변경안은 별도 전달). 이 변경 전에는 `korag.py` 의 `prepare()` 를 돌리지 않는다.

## 실행한 검사
- [ ] 모듈 테스트 `uv run pytest packages/<모듈>`
- [ ] 조립 테스트 `uv run pytest app` (common·app 변경 시)
- [ ] (경계 확인) `python .github/scripts/import_lint.py`

스크립트 결과 확인 (실제 parquet: law PDF 104개, qa 2,611문항):
- `--pdf`: 처음 실행은 PDF 104개 새로 저장, 다시 실행하면 104개 건너뜀, 문서 목록은 내용이 같아 그대로 둔다.
- `--qa`: 처음 실행은 새로 만듦, 다시 실행하면 `같음(그대로 둠)`, 일부러 바꾼 파일은 `바뀜(기존 삭제 후 새로 만듦)`.
- `--all`: PDF 104개 덮어씀, 골든데이터셋 덮어씀. `PDF 확인: 문항 2611개 중 2611개 확인완료 / 파일 103개 중 103개 확인완료`.
- 매니페스트 `metadata.parquet.row_index` 104개 모두 parquet 안의 실제 행 이름과 일치한다.
- 골든데이터셋: train 2,170 / dev 154 / val 287 = 2,611문항. 키는 `id, split, category, sources, question, question_type, noised_questions, answer` 로 전부 같다. 매니페스트는 train 67 / dev 17 / val 20, `D:` 로 시작하는 날짜 없음.

## 검토자가 볼 곳
- 먼저 볼 파일: `packages/data/src/data/convert_sources_pdfs.py` 의 `main()`(옵션 처리), `write_if_changed()`(`--qa` 비교), `convert_sources(overwrite)`. 나머지는 문서와 결과 파일이다.
- 판단이 필요한 결정: 메뉴를 없애서 `python …convert_sources_pdfs.py` 만으로는 실행되지 않는다(옵션 필수). 이 스크립트를 부르는 다른 문서나 코드가 있으면 옵션을 붙여야 한다. `source`·`pages` 를 없애고 `sources` 만 둔 것은 공통 계약(`QAItem`) 변경이 필요한 결정이다.
- 리뷰어가 해 볼 것: `--pdf` 를 두 번 실행해 두 번째가 전부 건너뛰는지, `--qa` 를 두 번 실행해 `같음(그대로 둠)` 이 나오는지 본다.
- 알려진 한계: `--pdf` 는 파일명만 보므로 같은 이름인데 내용이 바뀐 PDF 는 갱신하지 않는다. 그 경우 `--all` 로 덮어쓴다. `metadata.pdf` 의 날짜는 ISO 8601(시간대 포함)로 바꿔 저장하고, 빈 값은 `null` 이다.

## 에이전트 사용
- [x] Claude Code 등 에이전트가 코드를 작성했다 (작성자가 diff 를 모두 읽었다)

===== 본문 끝 (이 줄 위까지) =====
