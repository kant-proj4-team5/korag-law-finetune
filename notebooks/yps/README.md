# notebooks/yps — Colab 학습 전후 테스트 (개발 문항)

| 실행 | 결과 이름 | 모델 | 지문 · 프롬프트 |
|---|---|---|---|
| A | `base_pdf` (보고서 표기 "pdf 원문") | base | 근거 쪽 PDF 본문 + 기존 프롬프트 (2026-12-04 고정) |
| B-1 | `base` | base | 문항의 `gold_chunks` + 서비스 프롬프트 (generation 모듈) |
| B-2 | `sft` | SFT | B-1 과 같음 |

## 1. 빠른 실행

### 1-1. 준비 (한 번)

1. 업로드 폴더를 만든다 (평가 담당 한 사람이 만들어 공유한다). 골든데이터셋은 저장소에 없으므로 따로 받은 것을 `artifacts/golden_dataset/qa/{train,dev,val}/` 에 먼저 둔다. PDF 는 `packages/data/raw/pdf/` 에 둔다.

   ```powershell
   uv run python notebooks/yps/make_upload.py --all --with-train
   ```

2. 출력 `artifacts/evaluation/colab_evaluation/` 을 자기 Drive 에 올린다. 경로는 각자 환경에 맞춰 정하고, 두 노트북 1번 셀의 `DATA_DIR` 을 그 경로로 고친다 (기본값 `/content/drive/MyDrive/Colab Notebooks/kant-proj4-team5/colab_evaluation`).
3. Colab 런타임 유형을 **L4** 로 고른다.
4. 로컬 `.env` 에 심판 키 `EVAL_JUDGE_API_KEY` 를 넣는다 (`EVAL_JUDGE_MODEL` 등 나머지는 `.env.example` 값).
5. HF 에 올릴 때만 Colab 비밀값(🔑) `HF_UPLOAD_TOKEN` 에 팀 `teamNN-upload` 토큰을 넣는다.

### 1-2. Colab 실행 — 사람이 적는 칸

두 노트북 모두 **1번 셀(설정)만** 고치고 '모두 실행'한다. 0번 셀이 설치 뒤 세션을 다시 시작하면 다시 '모두 실행'한다.

| 노트북 | 적는 칸 | 값 |
|---|---|---|
| 두 노트북 모두 | `DATA_DIR` | 자기 Drive 에 올린 폴더 경로 (`/content/drive/MyDrive/...`) |
| `context_colab.ipynb` | `LIMIT` | `None` (전체 218문항, 근거 문서 없는 예외 16개 포함) |
| | `RESUME` | 끊겼을 때만 그 실행의 STAMP (예: `"20261205_1500"`) |
| `finetune_colab.ipynb` | `RUN_NAME` | 자기 이름 (영문 소문자, 예: `"yps"`) |
| | `BASE_RUN` | context 노트북 결과 폴더 이름 (예: `"20261205_1500_base"`, 그 노트북 마지막 셀이 출력) |
| | `RESUME` | 끊겼을 때만 그 실행의 STAMP |
| | 학습 설정 | 기본값 그대로 (아래 2-4) |

결과는 Drive `eval/<STAMP>_sft_<이름>_e<n>of3/` 에 에포크마다 폴더 하나씩 생긴다. 폴더마다 A · B-1 결과가 복사돼 있다.

### 1-3. 로컬 판정과 최종 보고서

1. Drive 에서 에포크 폴더들을 내려받는다 (Drive 가 만든 zip 그대로).
2. 처음 한 번 설치한다.

   ```powershell
   uv sync --all-packages --extra ragas
   ```

3. 심판 판정 · RAGAS · 보고서를 한 번에 만든다. 끊기거나 실패가 남으면 같은 명령을 다시 실행한다.

   ```powershell
   uv run --env-file .env python -m evaluation.pipeline "<받은 zip>" --open
   ```

4. **사람 검수** — 실행 폴더마다 `artifacts/evaluation/colab_evaluation/eval/<실행 폴더>/eval/judge_dev_llm.csv` 를 연다.
   - `review_target` 이 Y 인 행의 `review_<라벨>_<기준>` 칸에 Y/N 을 적는다.
   - 적는 동안 `judge_<라벨>_<기준>` · `<라벨>_judge_reason` 칸은 숨긴다.
   - 보고서 일치율 표에서 판단이 '<심판 모델> 값 사용'(지금은 'gpt-5.6-luna 값 사용')이 아닌 기준은 모든 행의 그 기준 칸을 채운다.
5. **최종 보고서** — 심판을 다시 부르지 않고 사람 값을 반영해 다시 만든다.

   ```powershell
   uv run --env-file .env python -m evaluation.pipeline "artifacts/evaluation/colab_evaluation/eval/<실행 폴더>" --skip-judge --skip-ragas --open
   ```

   결과: `<실행 폴더>/eval/report_dev.md` · `report_dev.html` (`--open` 이면 HTML 을 브라우저로 연다).
6. 에포크는 평가 README(`packages/evaluation/README.md`)의 '버전 선택 규칙'으로 고른다.
7. HF 제출은 finetune 노트북에서 한다.
   - 올리기: `RESUME` = 학습 STAMP, `UPLOAD_TO_HF = True`, `UPLOAD_EPOCH` = 고른 에포크로 '모두 실행'.
   - 복원 확인: 새 런타임에서 `MODE = "restore"`, `RESTORE_RUN` = 학습 실행 폴더 이름(`sft/` 아래)으로 '모두 실행'.

## 2. 같은 실험 환경을 만들 때 맞출 것

노트북을 따로 만들어도 아래를 맞추면 같은 기준으로 비교된다. 2-1 · 2-3 · 2-5 가 다르면 비교표가 멈추고, 2-4 는 자동으로 걸리지 않는다.

### 2-1. 실행 환경

| 항목 | 값 |
|---|---|
| GPU | L4 |
| 라이브러리 | transformers 4.57.6 · unsloth / unsloth_zoo 2026.11.6 · peft 0.21.2 · trl 0.22.2 · bitsandbytes 0.50.2 · accelerate 1.15.0 · pymupdf 2.2.\* |
| 함께 설치 | torchao 0.18.0 · huggingface_hub 0.36.2 · datasets 4.3.0 · tokenizers 0.22.2 · safetensors 0.8.0 · sentencepiece 0.2.2 · protobuf 6.33.6 · langchain-core |
| torch | Colab 기본 설치본 (지금 2.14.1+cu130). 고를 수 없으니 같은 기간에 돌린다 |

설치 명령 (설치 뒤 세션 다시 시작):

```python
pip = [sys.executable, "-m", "pip", "install", "--quiet"]
subprocess.run(pip + ["huggingface_hub==0.36.2", "transformers==4.57.6", "datasets==4.3.0", "tokenizers==0.22.2",
                      "safetensors==0.8.0", "sentencepiece==0.2.2", "protobuf==6.33.6", "pymupdf==2.2.*",
                      "langchain-core"], check=True)
subprocess.run(pip + ["--no-deps", "unsloth==2026.11.6", "unsloth_zoo==2026.11.6", "peft==0.21.2", "trl==0.22.2",
                      "bitsandbytes==0.50.2", "accelerate==1.15.0", "torchao==0.18.0"], check=True)
```

### 2-2. 모델 불러오기

| 항목 | 값 |
|---|---|
| 기본 모델 | `unsloth/Qwen3-14B-unsloth-bnb-4bit` |
| 리비전 | `46105e245750aad3be7fd1d81c21cb03a0e438ed` |
| 불러오기 | `FastLanguageModel.from_pretrained(..., revision=리비전, max_seq_length=3072, load_in_4bit=True, dtype=torch.bfloat16)` |
| 채팅 템플릿 | 토크나이저 기본 템플릿, `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` |

### 2-3. 입력과 생성

| 항목 | 값 |
|---|---|
| 개발 문항 | `data/dev_items.jsonl` 218문항(근거 문서 없는 예외 16개 포함), 순서 그대로 |
| B 형식 (B-1 · B-2) | 지문은 문항의 `gold_chunks` 를 순서 그대로 (`colab_data.chunk_passages`), 프롬프트는 `generation.prompt.build_messages`. 학습 데이터만 지문 순서를 문항마다 고정 시드로 섞는다 (`colab_data.shuffle_train_passages`, 팀 학습 데이터와 같은 순서) |
| A 형식 | 지문은 근거 쪽 PDF 본문 (`colab_data.PdfPages`), 프롬프트는 `colab_data.build_messages_pdf` |
| 입력 한도 | 지시문 + 질문 + 지문 ≤ 2,560토큰 (Qwen3-14B 토크나이저로 센다. 총 3,072 = 입력 2,560 + 답 512) |
| 생성 설정 | `max_new_tokens=512` · `do_sample=False` (greedy) · `enable_thinking=False` |

### 2-4. 학습

| 항목 | 값 |
|---|---|
| 학습 문항 | `data/train_items.jsonl` (`artifacts/golden_dataset/qa/train/` 의 골든데이터셋. 기본 파일 `law_golden_dataset_train.jsonl` 이 있으면 뺀다). 개발 문서 · 최종 평가 문항은 넣지 않는다 |
| 학습 입력 | B 형식 (`gold_chunks` + 서비스 프롬프트) + 참고 답. 손실은 답 부분에만 |
| LoRA | `r=16` · `lora_alpha=32` · `lora_dropout=0` · `bias="none"` · 대상 `q_proj` `k_proj` `v_proj` `o_proj` `gate_proj` `up_proj` `down_proj` · `use_gradient_checkpointing="unsloth"` |
| 학습 설정 | 3 에포크 · 학습률 1e-4 · 배치 1 × 누적 4 · `warmup_steps=4` · `adamw_8bit` · `weight_decay=0.01` · `linear` 스케줄러 · bf16 · 시드 42 |
| 저장 | 에포크마다 어댑터 저장 (`adapter_e<n>`), 에포크마다 B-2 평가 |

`r` 16 초과 · 다른 모델 · 리비전 · 채팅 템플릿은 학습 전에 튜터 확인.

### 2-5. 결과 기록

- 평가 모듈 `Runner` 로 실행한다. 실행 이름은 `base_pdf`(A, `condition="pdf"`) · `base`(B-1) · `sft`(B-2).
- `eval/dev_<실행>.env.json` 에 아래 네 칸을 같은 형식으로 남긴다. 실행끼리 다르면 비교표가 멈춘다.

```python
PINNED = ("torch", "transformers", "unsloth", "unsloth_zoo", "peft", "trl", "bitsandbytes", "accelerate", "pymupdf")
env = {
    "base_model": f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION}",
    "gpu": torch.cuda.get_device_name(0),
    "packages": {p: importlib.metadata.version(p) for p in PINNED},
    "generation": {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "enable_thinking": False},
}
```

## 3. 노트북

### `context_colab.ipynb` — 약 40분

- L4 확인, 고정 버전 설치, `code.zip` 불러오기, 실행 환경 기록
- 기본 모델 불러오기 (리비전 고정, 4bit · bf16)
- A: 개발 218문항을 근거 쪽 PDF 본문 + 기존 프롬프트로 생성 (`dev_base_pdf`)
- B-1: 같은 문항을 `gold_chunks` + 서비스 프롬프트로 생성 (`dev_base`, finetune 노트북의 `BASE_RUN`)
- 판정 전 요약 보고서, 끊기면 `RESUME` 으로 남은 문항부터

### `finetune_colab.ipynb` — 약 85분 (`_hard` 171문항으로 학습했을 때)

지금 학습 데이터(train `_hard` 2,721문항, 에포크당 약 240만 토큰)는 그때보다 훨씬 커서 학습 시간이 그만큼 늘어난다 (아직 재지 않았다).

- 실행 환경 · 입력이 B-1 과 같은지 확인, 학습 문항에 개발 문서가 섞이면 멈춤
- 학습 문항 토큰화 (답 부분에만 손실), val loss 진단용 문항 준비
- LoRA SFT 3 에포크, 에포크마다 어댑터 저장 · val loss 기록 · 학습 전후 답 비교
- 에포크마다 B-2 생성, A · B-1 결과를 복사해 폴더 하나로 비교, 판정 전 요약 보고서
- (선택) HF 업로드, `MODE = "restore"` 로 새 런타임에서 HF 어댑터 복원 확인
