"""평가 모듈 테스트 (담당: 평가). 자유롭게 추가한다. 판정 기준 '개수'처럼 바뀔 값은 고정하지 않는다."""

from evaluation import CRITERIA


def test_criteria_have_names_and_descriptions():
    assert all(k and v for k, v in CRITERIA.items())


# TODO(evaluation): 판정 집계(기준별 충족 수, 개선/유지/악화), 실패를 미충족으로 분모에 포함하는 테스트


# ---------- 판정 시트 (STEP 1 base → STEP 4 sft 순서로 만들어도 사람이 적은 판정이 남아야 함) ----------

import csv
import json

import pytest


class _Data:
    def load_corpus(self):
        return []


def _write_run(d, version, qids):
    rows = [{"qid": q, "question": "Q" + q, "reference_answer": "A", "retrieved_ids": ["p"], "status": "ok",
             "answer": f"{version} 답", "messages": [{"role": "user", "content": q}]} for q in qids]
    (d / f"dev_{version}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


@pytest.fixture
def ev(tmp_path, monkeypatch):
    from evaluation import SimpleEvaluator

    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    (tmp_path / "eval").mkdir()
    return SimpleEvaluator(_Data(), None, None, 2), tmp_path / "eval"


def test_sheet_keeps_human_judgments_when_new_version_added(ev):
    e, d = ev
    _write_run(d, "base", ["1", "2"])
    e.make_sheet("dev")
    path = d / "judge_dev.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    first_criterion = next(c for c in rows[0] if c.startswith("base_c"))
    rows[0][first_criterion], rows[0]["note"] = "Y", "근거 확인"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _write_run(d, "sft", ["1", "2"])
    e.make_sheet("dev")
    row = next(csv.DictReader(path.open(encoding="utf-8-sig")))
    assert row[first_criterion] == "Y" and row["note"] == "근거 확인" and row["sft_answer"] == "sft 답"


def test_sheet_rejects_versions_with_different_items(ev):
    from common.errors import DataValidationError

    e, d = ev
    _write_run(d, "base", ["1", "2"])
    _write_run(d, "sft", ["2", "1"])  # 순서가 바뀐 실행 → 다른 문항의 답이 한 행에 섞이면 안 됨
    with pytest.raises(DataValidationError, match="문항 목록"):
        e.make_sheet("dev")
