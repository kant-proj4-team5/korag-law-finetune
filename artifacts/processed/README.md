# artifacts/processed — 처리 결과 파일

`packages/data` 가 만든 결과 파일을 모아 두는 폴더다. 환경변수 `ARTIFACTS_DIR` 를 쓰면 `<ARTIFACTS_DIR>\processed\` 가 이 폴더 역할을 한다.
PDF · parquet 같은 큰 원본은 여기가 아니라 `packages\data\raw\` 에 있고 커밋하지 않는다.

## 어떤 파일을 어떻게 만드나

`sources_law_pdfs.json`, `law_doc_manifest.jsonl`, `law_qa_pdf_check.json` 은 `convert_sources_pdfs.py` 가 만든다. (`corpus.jsonl`, `items_*.jsonl`, `dropped_items.jsonl` 은 그 결과를 읽어 `korag.py` 의 `prepare()` 가 만든다: `uv run python -c "from data.korag import KoRAGDataProvider as K; print(K().prepare())"`) 프로젝트 루트에서 실행한다.

| 파일 | 만드는 옵션 | 실행 |
|---|---|---|
| `sources_law_pdfs.json` | `--all`, `--pdf` | `uv run python packages\data\src\data\convert_sources_pdfs.py --pdf` |
| `law_doc_manifest.jsonl` | `--all`, `--pdf` | 위와 같음 (내용이 달라졌을 때만 다시 만든다) |
| `law_qa_pdf_check.json` | `--all`, `--qa` | `uv run python packages\data\src\data\convert_sources_pdfs.py --qa` |

`--all` 은 세 파일을 모두 만든다. 옵션별 동작과 입력(parquet)·다른 출력(PDF, 골든데이터셋)은 `packages\data\src\data\README.md` 를 본다.

## 파일 목록

| 파일명 | 만든 곳 | 설명 |
|---|---|---|
| `sources_law_pdfs.json` | `convert_sources_pdfs.py` | PDF 별 점검 결과. PDF 한 개당 항목 한 개 (104개) |
| `law_doc_manifest.jsonl` | `convert_sources_pdfs.py` | 문서 목록. 문서 한 개당 한 줄 (104줄). `use`·`comment` 는 사람이 채운다 |
| `law_qa_pdf_check.json` | `convert_sources_pdfs.py` | 골든데이터셋의 `source` 가 PDF 폴더에 있는지 확인한 결과 |
| `corpus.jsonl` | `korag.py` `prepare()` | 검색 코퍼스. 쪽 하나당 한 줄 (`doc_id`, `source`, `page`, `text`) |
| `items_train.jsonl` | `korag.py` `prepare()` | train 문항 (`QAItem` 형식: `qid`, `split`, `sources`, `question`, `answer`) |
| `items_dev.jsonl` | `korag.py` `prepare()` | dev 문항 |
| `items_final.jsonl` | `korag.py` `prepare()` | final 문항 = 제공받은 val (마지막 시험용) |
| `dropped_items.jsonl` | `korag.py` `prepare()` | 버린 문항과 이유 (`qid`, `sources`, `reason`, `file`) |
| `<이름>_<날짜시간>.json(l)` | 위 스크립트 | 같은 이름의 결과가 다시 만들어질 때 기존 파일을 보관한 것. 예) `law_doc_manifest_20261130192629.jsonl` |

보관본은 `_YYYYMMDDHHMMSS` 를 붙여 남긴다. 최신본은 날짜 없는 이름이다. (`law_qa_pdf_check_202611301803.json` 처럼 분까지만 있는 것은 예전 형식이다.)

## 키 설명

### law_doc_manifest.jsonl, 골든데이터셋 jsonl

키별 설명은 `packages\data\src\data\README.md` 의 「키 설명」을 본다. (`doc_id`, `doc_type`, `metadata.parquet`, `metadata.pdf`, `sources` 등. 같은 내용을 두 곳에 적지 않는다.)

### sources_law_pdfs.json

최상위는 리스트이고, 항목은 PDF 한 개다.

| 키 | 타입 | 뜻 |
|---|---|---|
| `doc_id` | str | 문서 ID. 매니페스트의 `doc_id` 와 같다 |
| `name` | str | 원래 PDF 파일명 (골든데이터셋의 `source` 와 같다) |
| `split` | str | 분할. `train` / `dev` / `val` (PDF 폴더 이름과 같다. dev 는 제공받은 train 에서 뗀 문서, val 은 마지막 시험용) |
| `total_pages` | int | PDF 쪽수. 열기 실패하면 `null` |
| `pdf_path` | str | `<프로젝트 루트>` 기준 상대경로 (`/` 구분). 예) `packages/data/raw/pdf/train/법인세법_시행규칙.pdf` (dev 문서는 `raw/pdf/dev/…`, val 문서는 `raw/pdf/val/…`) |
| `embedded_files` | object | **있을 때만.** PDF 에 붙은 첨부파일. `count`(개수), `names`(이름 목록) |
| `pdf_signatures` | int | **있을 때만.** 파일 안에 `%PDF-` 가 2번 이상 나올 때 그 횟수 (PDF 를 이어 붙인 파일 의심) |
| `cases` | int | **사례집일 때만.** 질의제목(사안) 개수 |
| `error` | str | **있을 때만.** PDF 를 열지 못했을 때의 오류 내용 |

### law_qa_pdf_check.json

최상위는 객체이고 `summary` 와 `files` 두 키가 있다.

`summary` — 전체 요약

| 키 | 타입 | 뜻 |
|---|---|---|
| `rows_total` | int | 골든데이터셋 전체 문항 수 (train + dev + val) |
| `rows_ok` | int | PDF 가 같은 분할 폴더에서 확인된 문항 수 |
| `files_total` | int | 문항이 가리키는 서로 다른 PDF 파일 수 |
| `files_ok` | int | 그중 확인된 파일 수 |
| `missing_files` | list[str] | PDF 가 어디에도 없는 파일명 |
| `split_mismatch_files` | list[str] | 파일은 있는데 문항의 분할과 다른 폴더에 있는 파일명 |
| `pdf_in_both_folders` | list[str] | train·dev·val 폴더 중 두 곳 이상에 같은 이름으로 있는 파일명 |
| `checked_at` | str | 확인한 시각 `YYYYMMDDHHMM` |

`files[]` — `source` 별 결과

| 키 | 타입 | 뜻 |
|---|---|---|
| `source` | str | PDF 파일명 |
| `qa_train_rows` | int | 이 파일을 근거로 하는 train 문항 수 |
| `qa_dev_rows` | int | 이 파일을 근거로 하는 dev 문항 수 |
| `qa_val_rows` | int | 이 파일을 근거로 하는 val 문항 수 |
| `pdf_found` | bool | 문항의 분할 폴더에서 PDF 를 찾았는가 |
| `pdf_path` | str / null | 찾은 PDF 경로. 못 찾았으면 `null` |
| `split_mismatch` | bool | **있을 때만.** 다른 분할 폴더에만 있을 때 `true` |
| `pdf_path_found` | str | **있을 때만.** 다른 폴더에서 찾은 경로 |

확인완료 기준: train 문항의 PDF 는 `raw\pdf\train` 에, dev 문항은 `raw\pdf\dev` 에, val 문항은 `raw\pdf\val` 에 있어야 한다.

## 참고

- `law_doc_manifest.jsonl` 의 `use`, `comment` 는 사람이 적는 칸이며, 다시 만들어도 같은 `doc_id` 의 값을 이어받는다.
