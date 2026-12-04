"""팀이 정하는 값과 판정 칸 이름. 판정자 · 문항 수 · 시드를 바꿀 때는 이 파일만 연다."""

from __future__ import annotations

from typing import get_args

from common.constants import MIN_FINAL_JUDGED
from common.types import ModelVersion, Stage
from evaluation.criteria import CRITERIA

STAGES: tuple[Stage, ...] = get_args(Stage)  # dev, final
VERSIONS: tuple[str, ...] = get_args(ModelVersion)  # base, sft, dpo, mock

# ---------- 판정 계획 (팀 결정) ----------
JUDGES = ("윤필수", "이정원")  # 판정자. 시트 파일은 j1, j2 순서
JUDGE_SEED = 1211  # 직접 판정 문항 추출 · 답변 순서 섞기 시드. 판정 계획 파일에 기록된다
FINAL_JUDGED_COUNT = MIN_FINAL_JUDGED  # 최종 평가에서 직접 판정할 문항 수 (발제 최소 20). 최종 실행 전에만 바꾼다
OVERLAP_COUNT = 15  # 두 판정자가 함께 판정할 문항 수. 개발 154문항의 약 10% (2026-12-04). 판정 계획을 처음 만들 때 고정된다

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
