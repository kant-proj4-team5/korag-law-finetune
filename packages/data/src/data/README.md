# convert_sources_pdfs.py

허깅페이스 `LDCC/korag` 의 parquet(law 분야만)에서 PDF 와 골든데이터셋(qa)을 꺼내 정리한다.
경로는 현재 폴더가 아니라 **이 스크립트의 위치** 기준이다. 프로젝트 루트는 이 파일 위치에서 위로 올라가며 `packages\data` 가 있는 폴더를 찾아 정한다.
어느 폴더에서 실행하든, 어느 컴퓨터에서든 같다. 실행하면 맨 위에 `프로젝트 루트`, `parquet · PDF`, `qa · 골든데이터셋`, `결과 폴더` 경로가 나온다.

## 분할 (train / dev / val)

- **val**: 제공받은 val 그대로. 학습·개발에 쓰지 않고 마지막 시험(final)으로만 쓴다.
- **train / dev**: 제공받은 train 을 **문서 단위**로 나눈 것. 골든데이터셋(train)에 문항이 있는 문서를 문서 id 해시 순으로 5개마다 1개씩 dev 로 뗀다.
  한 문서가 train 문항의 20% 이상이면(사례집) dev 에 넣지 않는다. 같은 입력이면 항상 같은 결과다.
- 규칙(`DEV_EVERY`, `DEV_BIG_SHARE`, `dev_docs()`)은 `convert_sources_pdfs.py` 안에 있다. `korag.py` 는 규칙을 쓰지 않고 이미 나뉜 `raw\qa\{train,dev,val}` 를 읽는다. 바꾸면 dev 목록이 달라지므로 학습 전에만 바꾼다.
- 문서(PDF)와 문항이 같은 폴더 이름으로 나뉜다: `raw\pdf\{train,dev,val}\`, `raw\qa\{train,dev,val}\`.
- 이미 `raw\pdf\train\` 에 있던 dev 문서는 실행하면 `raw\pdf\dev\` 로 자동으로 옮겨진다.

## 폴더 (`<프로젝트 루트>` 기준)

| 폴더 | 들어 있는 것 |
|---|---|
| `packages\data\raw\pdf\` | sources parquet 2개 (`train-00008-of-00009`, `validation-00001-of-00002`) + 꺼낸 PDF (`train\`, `dev\`, `val\`) |
| `packages\data\raw\qa\` | qa parquet 2개 (`train-00000-of-00001-…`, `validation-00000-of-00001-…`) + 골든데이터셋 jsonl (`train\`, `dev\`, `val\`) |
| `artifacts\processed\` | 결과 json, 문서 목록 `law_doc_manifest.jsonl` (환경변수 `ARTIFACTS_DIR` 가 있으면 `<ARTIFACTS_DIR>\processed\`) |

## parquet 이 없으면 자동으로 받는다

위 폴더에 parquet 이 없으면 실행할 때 허깅페이스에서 받는다. 이미 있으면 받지 않는다.

- 임시 파일(`.part`)로 받고, **크기와 행 수가 정상 파일과 같을 때만** 이름을 바꾼다. 다르면 버리고 알려 준다. (정상 파일: sources 42,691,243B / 45,923,315B, qa 3,318,995B / 325,232B)
- 연결이 끊기면 3번까지 다시 시도한다. 주소가 틀렸거나(404 등) 권한 문제이면 다시 시도하지 않는다.
- 받지 못하면 직접 받을 주소와 파일을 놓을 위치를 알려 주고 멈춘다.
- 받는 주소의 버전은 스크립트 위쪽 `HF_REVISION`(기본 `main`)이다. 다시 돌려도 같은 결과가 필요하면 커밋 해시로 고정한다.
- 새 라이브러리 없이 파이썬 기본 기능(`urllib`)으로 받는다.

## 실행 (옵션으로 고른다)

프로젝트 루트에서 실행한다. **옵션 없이 실행하면 사용법만 나오고 끝난다.** 옵션은 하나만 쓴다.

| 옵션 | 언제 쓰나 | 실행 |
|---|---|---|
| `--all` | 전부 다시 만들 때. sources(PDF · 결과 json · 문서 목록) → qa(골든데이터셋 · PDF 확인) 순서로 돈다. 이미 있는 PDF·골든데이터셋도 덮어쓴다 | `uv run python packages\data\src\data\convert_sources_pdfs.py --all` |
| `--qa` | 골든데이터셋만 갱신할 때 | `uv run python packages\data\src\data\convert_sources_pdfs.py --qa` |
| `--pdf` | PDF 가 빠졌는지 확인하고 없는 것만 채울 때 | `uv run python packages\data\src\data\convert_sources_pdfs.py --pdf` |

### 옵션별 동작

**`--all`**
1. sources: parquet 에서 PDF 104개를 꺼내 `train\`, `dev\`, `val\` 폴더에 나눠 저장한다 (이미 있어도 덮어쓴다).
2. 결과 json(`sources_law_pdfs.json`)과 문서 목록(`law_doc_manifest.jsonl`)을 만든다.
3. qa: 골든데이터셋 jsonl 을 train / dev / val 세 파일로 새로 만든다 (이미 있어도 덮어쓴다).
4. PDF 확인 결과 json(`law_qa_pdf_check.json`)을 만든다.

**`--qa`**
1. parquet 에서 새로 만든 내용과 기존 골든데이터셋 jsonl 을 비교한다.
2. 내용이 같으면 그대로 둔다. 다르면 기존 파일을 지우고 새로 만든다. 파일이 없으면 새로 만든다.
3. PDF 확인 결과 json 은 기존 파일에 `_날짜시간`을 붙여 보관하고 새로 만든다.
4. 화면에 파일별로 `[같음(그대로 둠)]`, `[바뀜(기존 삭제 후 새로 만듦)]`, `[새로 만듦]` 이 표시된다.

**`--pdf`**
1. 저장해야 할 PDF 104개의 **파일명만** 확인한다. 내용은 비교하지 않는다.
2. 없는 것만 만들고, 있으면 건너뛴다. (예전 `d_xxxxxxxx.pdf` 이름이 있으면 새 이름으로 바꾸고, train 폴더에 있던 dev 문서는 dev 폴더로 옮긴다)
3. 결과 json 과 문서 목록을 만든다. 문서 목록은 내용이 달라졌을 때만 다시 만들고 기존 파일은 `_날짜시간`을 붙여 보관한다.

`--all` 과 `--pdf` 는 parquet 을 읽어서 쪽수·메타데이터를 계산하므로 PDF 를 건너뛰어도 결과 json 은 전체 내용으로 만든다.
qa 는 PDF 폴더를 확인하므로 **PDF 가 없으면 `--pdf`(또는 `--all`)를 먼저** 실행한다.

## 생성되는 파일

| 만드는 옵션 | 위치 (`<프로젝트 루트>` 기준) | 파일명 | 설명 |
|---|---|---|---|
| `--all` `--pdf` | `packages\data\raw\pdf\train\` | `<원래 파일명>.pdf` (67개) | train law PDF. 파일명은 골든데이터셋의 `source` 와 같다 |
| `--all` `--pdf` | `packages\data\raw\pdf\dev\` | `<원래 파일명>.pdf` (17개) | dev law PDF (제공받은 train 에서 뗀 문서) |
| `--all` `--pdf` | `packages\data\raw\pdf\val\` | `<원래 파일명>.pdf` (20개) | val law PDF (마지막 시험용) |
| `--all` `--pdf` | `artifacts\processed\` | `sources_law_pdfs.json` | PDF 별 점검 결과 (쪽수, 첨부파일, 이어 붙인 PDF 여부, 열기 실패 등) |
| `--all` `--pdf` | `artifacts\processed\` | `law_doc_manifest.jsonl` | 문서 목록. 문서 한 개당 한 줄 (키 설명은 아래) |
| `--all` `--qa` | `packages\data\raw\qa\train\` | `law_golden_dataset_train.jsonl` | 골든데이터셋 train law 문항 (한 줄 = 한 문항) |
| `--all` `--qa` | `packages\data\raw\qa\dev\` | `law_golden_dataset_dev.jsonl` | 골든데이터셋 dev law 문항 (제공받은 train 에서 뗀 문서의 문항) |
| `--all` `--qa` | `packages\data\raw\qa\val\` | `law_golden_dataset_val.jsonl` | 골든데이터셋 val law 문항 (마지막 시험용) |
| `--all` `--qa` | `artifacts\processed\` | `law_qa_pdf_check.json` | qa 의 `source` 별로 PDF 가 같은 분할 폴더에 있는지 확인한 결과 |

- `artifacts\processed\` 는 환경변수 `ARTIFACTS_DIR` 가 있으면 `<ARTIFACTS_DIR>\processed\` 이다.
- 같은 이름의 결과 파일이 이미 있으면 기존 파일에 `_날짜시간`(예: `_20261130185712`)을 붙여 보관하고 새로 만든다. 자세한 것은 아래 「결과 파일 버전 관리」.
- 골든데이터셋 jsonl 은 날짜 없는 고정 이름이다. `--qa` 는 내용이 다를 때만 지우고 다시 만들고, `--all` 은 항상 새로 만든다.

### 항목 설명

- **sources_law_pdfs.json**: `doc_id`(파일명 해시 ID), `name`(원래 파일명), `split`(`train`/`dev`/`val`), `total_pages`, `pdf_path`.
  해당될 때만 `embedded_files`(첨부파일), `pdf_signatures`(`%PDF-` 2회 이상), `cases`(사례집의 사안 수), `error`.
- **law_doc_manifest.jsonl**: 문서 한 개당 한 줄. `use`, `comment` 는 사람이 쓰는 칸이고 기존 값을 이어받는다.
  `doc_type` 은 법령 PDF 표지(앞 3쪽)의 `[기획재정부령 제1041호, …]` 표기에서 읽은 공식 법령 구분이다: `법률` / `대통령령` / `부령` / `대법원규칙` (사례집은 `사례집`).
  표지에서 못 읽으면 파일명 끝 글자로 정하고, 실행 요약에 그 개수가 나온다. 라벨 이름은 스크립트 위쪽 `KIND_LABEL` 에서 바꾼다.
  `n_chars_total`, `empty_pages`, `toc_pages`, `tokens_*` 는 05번 스크립트가 계산한 값을 이어받으며, 새 문서는 `null`.
  `metadata` 는 새로 추가된 키(parquet 과 PDF 안의 정보). 키별 설명은 아래 「키 설명」.
- **`pdf_path`**: 두 json 모두 `<프로젝트 루트>` 기준 상대경로다. 예) `packages/data/raw/pdf/train/법인세법_시행규칙.pdf`
- **law_golden_dataset_*.jsonl**: `id`, `split`, `category`, `sources`, `question`, `question_type`, `noised_questions`, `answer`.
  (`sources` 는 새로 추가된 키. 키별 설명은 아래 「키 설명」)
  `id` 는 지금 데이터에서 train/dev/val 사이에 겹치지 않는다(확인함). 구분이 필요하면 `split` 과 함께 쓴다.
- **law_qa_pdf_check.json**: 맨 위 `summary` 에 "문항 N개 중 M개 / 파일 A개 중 B개 확인완료", 없는 파일 목록(`missing_files`),
  분할 불일치 목록(`split_mismatch_files`), train·val 폴더 양쪽에 같은 이름이 있는 파일(`pdf_in_both_folders`). `files` 에 `source` 별 결과.
  train 문항의 PDF 는 `raw\pdf\train` 에, dev 문항은 `raw\pdf\dev` 에, val 문항은 `raw\pdf\val` 에 있어야 확인완료로 센다. 다른 폴더에 있으면 `split_mismatch` 로 따로 표시한다.

## 키 설명

키 이름은 코드에서 쓰는 영어 그대로 두고, 뜻은 아래 표로 적는다.

### law_doc_manifest.jsonl (문서 한 개당 한 줄)

| 키 | 타입 | 뜻 |
|---|---|---|
| `doc_id` | str | 파일명으로 만든 문서 ID. `"d_" + sha1(파일명)[:8]` |
| `doc` | str | 원래 PDF 파일명 (골든데이터셋의 `source` 와 같다) |
| `doc_type` | str | 법령 구분. `법률` / `대통령령` / `부령` / `대법원규칙` / `사례집` |
| `category` | str | 분야. 지금은 항상 `law` |
| `split` | str | 분할. `train` / `dev` / `val` (PDF 가 들어 있는 폴더 이름과 같다. dev 는 제공받은 train 에서 뗀 것) |
| `n_pages` | int | PDF 쪽수 |
| `n_chars_total` | int / null | 전체 글자 수 (05번 스크립트 값을 이어받음, 새 문서는 null) |
| `empty_pages` | list / null | 글자가 없는 쪽 번호 (이어받음) |
| `toc_pages` | list / null | 목차 쪽 번호 (이어받음) |
| `tokens_total` | int / null | 전체 토큰 수 (이어받음) |
| `tokens_max_page` | int / null | 한 쪽 최대 토큰 수 (이어받음) |
| `pdf_bytes` | int | PDF 파일 크기(바이트) |
| `sha256` | str | PDF 내용 해시. 내용이 바뀌었는지 비교할 때 쓴다 |
| `pdf_path` | str | `<프로젝트 루트>` 기준 상대경로 (`/` 구분) |
| `use` | bool / null | 학습·검색에 쓸지 사람이 정하는 칸 (이어받음) |
| `comment` | str | 사람이 적는 메모 (이어받음) |
| `metadata` | object | 출처 정보. 아래 두 묶음 |

`metadata.parquet` — 이 PDF 를 꺼낸 parquet 의 정보 (출처 추적용)

| 키 | 타입 | 뜻 |
|---|---|---|
| `repo` | str | 허깅페이스 저장소. `LDCC/korag` |
| `file` | str | 저장소 안의 parquet 경로. 예) `sources/train-00008-of-00009.parquet` |
| `file_size` | int | parquet 파일 크기(바이트) |
| `file_rows` | int | parquet 전체 행 수 (law 외 분야 포함) |
| `row_index` | int | parquet 안에서 이 PDF 의 행 번호 (0부터) |
| `category` | str | parquet 에 적힌 분야 (`law`) |

`metadata.pdf` — PDF 파일 안에 적힌 정보 (PDF 문서 정보). **저작권·라이선스 항목은 PDF 안에 없다.** 값이 없으면 빈 문자열이 아니라 `null`.

| 키 | 타입 | 뜻 |
|---|---|---|
| `producer` | str / null | PDF 를 만든 프로그램. 법령 103개는 `iText 2.1.7 by 1T3XT`, 사례집은 `Acrobat Distiller 10.1.16 (Windows)` |
| `creator` | str / null | 원본 문서를 만든 프로그램 (사례집만 `PScript5.dll Version 5.2.2`, 나머지는 `null`) |
| `creation_date` | str / null | PDF 에 적힌 생성 시각. ISO 8601, 시간대는 PDF 에 적힌 그대로. 예) `2024-06-29T00:27:23+09:00` |
| `mod_date` | str / null | PDF 에 적힌 수정 시각. 같은 표기 |

### law_golden_dataset_{train,dev,val}.jsonl (문항 한 개당 한 줄)

| 키 | 타입 | 뜻 |
|---|---|---|
| `id` | str | 문항 번호. train/dev/val 사이에 겹치지 않는다 |
| `split` | str | `train` / `dev` / `val` |
| `category` | str | 분야 (`law`) |
| `sources` | list[object] | 근거 문서 목록. 문서가 여러 개이고 문서마다 쪽이 여러 개일 수 있다 |
| `sources[].doc_id` | str | 문서 ID. 매니페스트의 `doc_id` 와 같다 |
| `sources[].doc` | str | PDF 파일명. 매니페스트의 `doc` 와 같다 |
| `sources[].pages` | list[int] | 그 문서 안의 근거 쪽 번호(1부터) |
| `question` | str | 질문 |
| `question_type` | str | 질문 유형 (예: `정보 추출`) |
| `noised_questions` | list[str] | 질문을 바꿔 쓴 문장들 |
| `answer` | str | 정답 |

- 근거는 `sources` 로만 적는다. 최상위 `source`·`pages` 키는 없다 (`sources` 와 중복이라 뺐다).
- 지금 데이터는 전부 문서 1개라 `sources` 원소가 1개다. 문서가 여러 개인 문항은 원소를 더한다.
- `korag.py` 는 `raw\qa\{train,dev,val}\` 안의 `law_golden_dataset_<분할>*.jsonl` 을 모두 읽는다. 나중에 `law_golden_dataset_train_xxx.jsonl` 처럼 이름 뒤에 붙여 추가한 파일도 같이 읽는다.

## 골든데이터셋 확장 (contexts · `_hard` · 예외 문항)

`raw\qa\{train,dev,val}\` 안의 `law_golden_dataset_<분할>*.jsonl` 은 모두 읽힌다. 이름 뒤에 붙인 파일(`..._hard.jsonl` 등)도 같다.

| 파일 | 내용 |
|---|---|
| `law_golden_dataset_<분할>.jsonl` | 기본 골든. 문항 · 답 · `sources` 에 `contexts` 를 더한 것 |
| `law_golden_dataset_<분할>_hard.jsonl` | 어려운 문항 추가분. 답변은 `prompt.py` 형식 (결론 먼저, 문장 끝 괄호 근거) |

### `contexts` (→ `QAItem.gold_chunks`)

한 줄(한 문항)에 `contexts` 가 있으면 학습 입력 청크로 읽는다. 청킹 파일의 청크 하나가 항목 하나다.

| 키 | 뜻 |
|---|---|
| `doc_id` · `doc` | 문서 id · PDF 파일명 |
| `pages` | 청크가 걸친 쪽 (1부터) |
| `chunk_id` | 청킹 파일의 청크 id |
| `chunk_text` | 청크 본문 |
| `evidence` | `[{article, text}]` 답의 근거가 되는 부분. `text` 는 `chunk_text` 에 그대로 있어야 한다 (공백 · 줄바꿈은 무시). **빈 목록 = 일부러 넣은 오답 청크** |

- 근거 청크의 문서는 그 문항의 `sources` 안에 있어야 한다. 오답 청크의 문서는 같은 분할(train/dev/val)이어야 한다.
- `contexts` 가 있는데 문제가 있으면(없는 문서 · 쪽 범위 밖 등) 그 문항은 버리고 `dropped_items.jsonl` 에 이유를 남긴다.
- 평가 1단계(dev)의 지정 원문(`gold_passages()`)은 `contexts` 가 아니라 `sources` 의 쪽 본문이다.

### 기본 train 은 학습 문항에 넣지 않는다 (`TRAIN_INCLUDE_BASE`)

기본 골든 train(`law_golden_dataset_train.jsonl`)의 답변은 `prompt.py` 형식이 아니라서, 기본값은 **학습 문항에 넣지 않는다**. 학습은 `_hard` 문항(`prompt.py` 형식)으로 한다.
`korag.py` 위쪽의 `TRAIN_INCLUDE_BASE` 로 정한다. 값을 바꾸는 것도 PR 로 남긴다 (환경변수 · `.env` 로 바꾸지 않는다. 사람마다 학습 데이터가 달라지면 안 된다).

| | `TRAIN_INCLUDE_BASE = False` (기본) | `True` |
|---|---|---|
| `items_train.jsonl` (학습 문항) | `_hard` 만 | 기본 + `_hard` |
| `items_train_base.jsonl` | 뺀 기본 train 문항 | 비어 있음 |
| 요약 `train_base_excluded` | 뺀 문항 수 | 0 |

- 기본 파일은 이름이 정확히 `law_golden_dataset_train.jsonl` 인 파일이다. 이름 뒤에 붙인 파일(`_hard` 등)은 모두 학습 문항으로 읽는다.
- 뺀 문항의 문서도 문서 단위 분할 검사(`validate_split`)에는 센다. dev/final 은 영향이 없다.
- 학습 문항이 약 171개로 줄어드는 만큼, 기본 train 을 `prompt.py` 형식으로 다시 써서 더하는 것은 팀 결정 사항이다.

### 예외 문항

- `question_type` 이 `예외:` 로 시작하는 문항은 근거 문서가 없어도 된다 (`sources: []`: 범위 밖 · 인젝션 · 거절 등). 그 밖의 문항은 `sources` 가 비면 버린다.
- 계약(`QAItem`)은 빈 `sources` 를 **train 에만** 허용한다. dev_hard 16개 · val_hard 14개 예외 문항은 dev/final 허용 여부가 팀 결정 대기라서, 지금은 `dropped_items.jsonl` 에 이유를 남기고 건너뛴다 (원본 파일은 그대로 둔다).

### OCR 파일 위치

이미지 속 글자는 지정 원문(`gold_passages()`) 쪽 본문 뒤에 붙는다. 아래 두 파일이 `artifacts\processed\` 에 있어야 읽힌다.

- `artifacts\processed\ocr_chunks_train.jsonl`
- `artifacts\processed\ocr_chunks_val.jsonl`

검색용 파일은 `artifacts\retrieval\` 에 있으므로 **복사해서** `artifacts\processed\` 에 둬야 읽힌다. 없으면 경고만 나오고 OCR 글자 없이 진행한다.
평가를 돌리는 사람은 모두 같은 OCR 파일을 둔다 (PC 마다 지정 원문이 달라지면 평가가 버전 간 입력이 다르다고 비교를 멈춘다).

## 결과 파일 버전 관리

`sources_law_pdfs.json`, `law_qa_pdf_check.json`, `law_doc_manifest.jsonl` 은 최신본을 날짜 없는 이름으로 만들고,
같은 이름이 이미 있으면 기존 파일에 `_YYYYMMDDHHMMSS` 를 붙여 보관한다.

```
sources_law_pdfs.json                  ← 최신
sources_law_pdfs_20261130185712.json   ← 이전 결과
```

골든데이터셋 jsonl 은 고정 이름이다. `--qa` 는 내용이 같으면 그대로 두고, 다르면 기존 파일을 지우고 새로 만든다. `--all` 은 항상 덮어쓴다.

## 설정

- 파일 위쪽 `WRITE_RESULT_JSONL = True` 로 바꾸면 `sources_law_pdfs`, `law_qa_pdf_check` 를 `.jsonl` 로도 만든다 (기본 `False`).
- `HF_REVISION` 은 허깅페이스에서 받을 때의 버전(기본 `main`).
- 프로젝트 루트(`ROOT`)는 이 파일 위치에서 위로 올라가며 `packages\data` 가 있는 폴더를 찾아 정한다. `packages` 아래 어디로 옮겨도 고칠 것이 없다. (찾지 못하면 오류로 멈춘다)
- 결과 폴더는 환경변수 `ARTIFACTS_DIR`(팀 공용 설정과 같은 이름)가 있으면 그쪽 `processed` 에 만든다. 원본 parquet 과 PDF · 골든데이터셋은 `ARTIFACTS_DIR` 와 상관없이 `packages\data\raw\` 에 둔다.
