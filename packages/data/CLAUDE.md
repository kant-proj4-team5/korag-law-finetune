# CLAUDE.md — data (데이터 파이프라인)

담당: 이정원. 루트 `CLAUDE.md` 를 먼저 읽는다. 이 폴더 밖은 고치지 않는다.

## 역할

KoRAG 법률 원본을 내려받아 PDF 본문을 추출하고, 정제 · 문서 단위 분할을 거쳐 다른 모듈이 쓸 산출물을 만든다.

| 산출물 | 쓰는 곳 | 내용 |
|---|---|---|
| 학습 문항 | 학습 노트북 (SFT, `app.cli build-sft-data` 로 변환) | `load_items("train")` → `QAItem` (학습 입력은 `gold_chunks`. `gold_passages()` 는 평가 1단계 지정 원문) |
| 개발 · 최종 평가 목록 | evaluation | `load_eval_items("dev" \| "final")` → 학습 전에 고정한 `QAItem` 목록 |
| 검색용 코퍼스 | retrieval | `load_corpus()` → `Page`(본문 + `source` · 페이지)만. 평가 질문 · 참고 답변 없음 |
| 선호쌍 3쌍 이상 | 학습 노트북 (DPO 선택), README | `packages/data/preference_pairs.jsonl` → `PreferencePair` (`common.checks.validate_preference_pairs` 통과) |

## 받을 파일 (Hugging Face `LDCC/korag`)

| 용도 | 질문 파일 | PDF 파일 |
|---|---|---|
| train | `qa/train-00000-of-00001-ff527d7302819553.parquet` | `sources/train-00008-of-00009.parquet` (41MB) |
| 평가 (validation) | `qa/validation-00000-of-00001-9ae4c13eb9fc68ad.parquet` | `sources/validation-00001-of-00002.parquet` (44MB) |

질문 파일 필드: `question.content`, `source`(PDF 파일명 = 문서 기준), `pages`(근거 페이지), `answer`. `category=law` 만 쓴다.
원본과 가공 산출물은 `artifacts/`(`common.io.artifacts_dir`) 아래에 두고 커밋하지 않는다. 커밋하는 것은 내려받기 · 가공 코드뿐이다.

## 지킬 것

- `pages` 는 1쪽부터 센다. pymupdf 등 0부터 세는 라이브러리에서는 1을 뺀다 (22쪽 = 인덱스 21). 여러 쪽이면 순서대로 잇는다.
- 같은 PDF 가 여러 번 들어 있다. 파일명의 앞뒤 공백 · 줄바꿈을 정리한 뒤 파일명으로 중복을 지운다.
- 근거가 본문에 실제로 있는 문항만 남긴다. 튜터 기준은 "문맥 2,500토큰 이하, 답의 2글자 조각 겹침 0.6 이상" → 학습 1,995 / 평가 후보 245. 기준을 바꾸면 값과 남은 건수를 README 에 남긴다.
- 문서 단위로 나눈다. train → 학습용 · 개발용 (문서 단위), validation → 최종 평가 후보. 같은 문서가 두 묶음에 들어가지 않는다.
- 쏠림을 조정한다. 학습의 63% 가 「2023 상반기 법령해석사례집」 → 문서당 상한을 두거나 개별 법령(출입국관리법 시행규칙, 법인세법 시행규칙, 지하수법 등)을 섞는다. 평가는 「자본시장과 금융투자업에 관한 법률」에 몰려 있다 → 문서당 10개 상한이면 75개.
- 최종 평가 목록은 학습 전에 확정하고 파일로 남긴다. 확정 후에는 바꾸지 않는다.
- 학습 문항과 `context` 가 정확히 같은 평가 문항이 있는지 세어 evaluation 에 넘긴다.
- 선호쌍은 학습 문서에서만 만든다. "모른다" 쌍을 만들 때 답 없는 지문은 같은 법령의 다른 부분에서 고른다 (전혀 다른 문서면 학습할 게 없다).
- 문서당 상한과 학습 문항 수는 이 모듈에서 정해 train 분할에 반영한다 (법률 문서 84개 기준). 요약형 답이 많으면 "답이 원문에 그대로 있는 문항만" 같은 필터를 쓸지 검토한다.

## 끝내기 전에

`uv run pytest packages/data`, `python .github/scripts/import_lint.py`, 산출물 건수(문서 수 · 문항 수 · 제외 사유별 건수)를 보고한다.
