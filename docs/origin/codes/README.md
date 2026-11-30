# convert_sources_pdfs.py

`docs\origin` 의 원본 parquet(law 분야만)에서 PDF 와 골든데이터셋(qa)을 꺼내 `docs\processed` 에 정리한다.
경로는 모두 프로젝트 루트(`pyproject.toml` 이 있는 폴더) 기준이다.

## 실행

```powershell
cd <프로젝트 루트>        # ex) cd C:\work\korag-team
uv run python docs\origin\codes\convert_sources_pdfs.py
```

## 메뉴

| 입력 | 하는 일 |
|---|---|
| 1. qa | 골든데이터셋 jsonl 변환 + 근거 PDF 존재 확인 |
| 2. sources | parquet 에서 PDF 저장 + 점검 결과·매니페스트 생성 |
| 0 | 종료 (하위 메뉴의 0 은 뒤로) |

작업이 끝나면 상위 메뉴로 돌아온다. **2(sources) 를 먼저, 그다음 1(qa)** 순서로 실행한다.

2 에서 이미 있는 PDF 가 있으면 개수를 보여 주고 묻는다: `y` 덮어쓰기 / `s` 있는 건 건너뛰기 / `n` 취소.

## 생성되는 파일

| 위치 (`docs\processed\` 기준) | 만드는 메뉴 | 설명 |
|---|---|---|
| `pdfs\train\<원래 파일명>.pdf`, `pdfs\val\<원래 파일명>.pdf` | 2 | law PDF. 파일명은 qa 의 `source` 와 같다 |
| `sources_law_pdfs.json` | 2 | PDF 별 점검 결과 (아래 참고) |
| `law_doc_manifest.jsonl` | 2 | 문서 목록. PDF 를 새로 만들었거나 덮어쓴 경우에만 다시 만든다 |
| `qa_processed\train\law_golden_dataset_train.jsonl` | 1 | 골든데이터셋 train law 문항 (한 줄 = 한 문항) |
| `qa_processed\val\law_golden_dataset_val.jsonl` | 1 | 골든데이터셋 val law 문항 |
| `law_qa_pdf_check.json` | 1 | qa 의 `source` 별로 `pdfs\` 에 PDF 가 있는지 확인한 결과 |

### 항목 설명

- **sources_law_pdfs.json**: `doc_id`(파일명 해시 ID), `name`(원래 파일명), `split`, `total_pages`, `pdf_path`.
  해당될 때만 `embedded_files`(첨부파일), `pdf_signatures`(`%PDF-` 2회 이상), `cases`(사례집의 사안 수), `error`.
- **law_doc_manifest.jsonl**: 문서 한 개당 한 줄. `use`, `comment` 는 사람이 쓰는 칸이고 기존 값을 이어받는다.
  `n_chars_total`, `empty_pages`, `toc_pages`, `tokens_*` 는 05번 스크립트가 계산한 값을 이어받으며, 새 문서는 `null`.
- **law_golden_dataset_*.jsonl**: `id`, `split`, `category`, `source`, `pages`, `question`, `question_type`, `noised_questions`, `answer`.
  `id` 는 train/val 번호가 겹치므로 `split` 과 함께 쓴다.
- **law_qa_pdf_check.json**: 맨 위 `summary` 에 "문항 N개 중 M개 / 파일 A개 중 B개 확인완료", 없는 파일 목록. `files` 에 `source` 별 결과.

## 결과 파일 버전 관리

`sources_law_pdfs.json`, `law_qa_pdf_check.json`, `law_doc_manifest.jsonl` 은 최신본을 날짜 없는 이름으로 만들고,
같은 이름이 이미 있으면 기존 파일에 `_YYYYMMDDHHMMSS` 를 붙여 보관한다.

```
sources_law_pdfs.json                  ← 최신
sources_law_pdfs_20261130185712.json   ← 이전 결과
```

골든데이터셋 jsonl 은 고정 이름이라 다시 돌리면 덮어쓴다.

## 설정

파일 위쪽 `WRITE_RESULT_JSONL = True` 로 바꾸면 `sources_law_pdfs`, `law_qa_pdf_check` 를 `.jsonl` 로도 만든다 (기본 `False`).
