"""팀이 정하는 값과 판정 칸 이름. 판정자 · 문항 수 · 시드를 바꿀 때는 이 파일만 연다."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import get_args

from common.constants import MIN_FINAL_JUDGED
from common.types import ModelVersion, Stage
from evaluation.criteria import CRITERIA

STAGES: tuple[Stage, ...] = get_args(Stage)  # dev, final
VERSIONS: tuple[str, ...] = get_args(ModelVersion)  # base, sft, dpo, mock

# ---------- 입력 조건 (팀 결정, 2026-12-04) ----------
CONDITIONS = {"pdf": "지정 원문 PDF 쪽 + 기존 프롬프트"}
"""기본 입력(서비스와 같은 청크 + 서비스 프롬프트) 말고 따로 돌리는 입력 조건 → 설명.

실행 이름은 기본 입력이면 버전 그대로(base, sft), 다른 입력 조건이면 {버전}_{조건}(base_pdf)이다.
개발 문항: A = base_pdf, B-1 = base, B-2 = sft. A 대 B-1 은 컨텍스트 엔지니어링, B-1 대 B-2 는 파인튜닝 비교다.
"""
RUN_NAMES: tuple[str, ...] = (*(f"{v}_{c}" for c in CONDITIONS for v in VERSIONS), *VERSIONS)
"""결과 파일 이름에 쓰는 실행 이름 전부. 비교표의 실행 순서이기도 하다 (A · B-1 · B-2 순서가 되게 조건 실행을 앞에 둔다)."""
RUN_ALIASES = {"base_pdf": "A", "base": "B-1", "sft": "B-2"}
"""팀이 부르는 실행 이름. 입력 조건 실행(base_pdf)이 있을 때만 비교표에 함께 적는다."""
RUN_TITLES = {"base_pdf": "pdf 원문"}
"""보고서(비교표 · HTML)에 보이는 실행 이름. 없으면 실행 이름 그대로 쓴다. 결과 파일 이름 · 판정 파일 칸은 실행 이름 그대로다."""

# ---------- 판정 계획 (팀 결정) ----------
JUDGES = ("윤필수", "이정원")  # 판정자. 시트 파일은 j1, j2 순서
JUDGE_SEED = 1211  # 직접 판정 문항 추출 · 답변 순서 섞기 시드. 판정 계획 파일에 기록된다
FINAL_JUDGED_COUNT = MIN_FINAL_JUDGED  # 최종 평가에서 직접 판정할 문항 수 (발제 최소 20). 최종 실행 전에만 바꾼다
OVERLAP_COUNT = (
    15  # 두 판정자가 함께 판정할 문항 수. 개발 154문항의 약 10% (2026-12-04). 판정 계획을 처음 만들 때 고정된다
)

# ---------- LLM 심판 판정 + 사람 검수 (judge/llm.py · judge/review.py, 2026-12-05 초안) ----------
REVIEW_DISCORDANT = 20  # 검수 문항 중 심판 기준으로 파인튜닝 비교 결과가 갈린(개선 · 악화) 문항 수
REVIEW_OTHERS = 10  # 검수 문항 중 나머지에서 고르는 수. 갈린 문항이 모자라면 이쪽으로 채워 합계를 맞춘다
AGREEMENT_MIN = (
    0.8  # 기준마다 사람-심판 일치율이 이 값 이상이어야 그 기준의 심판 값을 결론에 쓴다. 심판 결과를 보기 전에 정한다
)
AGREEMENT_MIN_CELLS = 20  # 기준마다 검수 칸이 이만큼은 있어야 일치율로 판단한다 (한두 칸으로 0.8 판단이 뒤집히지 않게). 심판 결과를 보기 전에 정한다

# ---------- 팀 기준 판정 파일 (judge/standard.py, 2026-12-09) ----------
STANDARD_PATHS: Mapping[Stage, Path] = {"dev": Path("artifacts/evaluation/judge_standard/judge_dev_standard.jsonl")}
"""팀 기준 판정 파일 자리 (저장소 루트 기준). 파일은 커밋하지 않고 슬랙으로 받아 이 자리에 둔다."""
STANDARD_SHA256: Mapping[Stage, str] = {"dev": "694a276751effd05185f2a620ad1ee5ba8ebb3b4c00a228920d0c482069f42dd"}
"""팀 기준 판정 파일(윤필수가 만든 것)의 SHA-256. 이 값과 다른 파일로는 판정하지 않는다. 기준을 넓히면 이 값을 함께 바꾼다."""

# ---------- 판정 시트 칸 ----------
LABELS = "ABCD"  # 모델명 대신 보이는 답변 라벨
YES_NO = ("Y", "N")
NO_EVIDENCE_CHOICES = ("없다고 답함", "지어냄", "맞게 답함")  # 근거가 입력에 다 들어가지 않은 문항에서만 적는다
MISSING = "확인 안 됨"  # 모르는 값은 0 이 아니라 이 문구로 적는다

APPLIES_FIELDS = tuple(f"applies_{c}" for c in CRITERIA)
"""기준 해당 여부 칸 (Y/N). 모델 답을 보기 전에 해당 기준 시트에서 정하고, 판정자 시트에는 읽기 전용으로 보인다."""
ITEM_FIELDS = ("evidence_sentence", "note")
"""판정자가 문항 하나에 한 번 적는 칸 (근거 문장, 메모)."""
ANSWER_FIELDS = (*CRITERIA, "no_evidence")
"""답변마다 적는 칸 (기준별 Y/N, 근거가 없을 때 행동)."""

_RESERVED = (
    "answer",
    "status",
    "no_evidence",
)  # 판정 시트에서 <라벨>_answer · <라벨>_status · <라벨>_no_evidence 로 이미 쓰는 이름
if _clash := [c for c in CRITERIA if c in _RESERVED]:
    raise ValueError(f"판정 기준 이름 {_clash} 는 판정 시트의 다른 칸과 겹칩니다. criteria.py 에서 이름을 바꾸세요")
