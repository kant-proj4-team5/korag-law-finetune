"""2단계 판정: 해당 기준 시트 — 모델 답을 보기 전에 문항마다 해당 기준을 정하고 잠근다."""

import pytest

from common.errors import DataValidationError


def _runs(fakes, h, **options):
    ev = h.evaluator(fakes, overlap_count=0, **options)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    return ev


def test_first_sheet_call_makes_only_the_applies_sheet_without_answers(fakes, artifacts, h):
    ev = _runs(fakes, h)
    ev.make_sheet("dev")
    header, rows = h.read_csv(artifacts / "judge_dev_applies.csv")
    assert [r["qid"] for r in rows] == ["d1", "d2", "d3"]
    assert f"applies_{h.C}" in header and not [c for c in header if c.startswith(("A_", "B_")) or c.endswith("_status")]
    assert not (artifacts / "judge_dev_j1.csv").exists() and not (artifacts / "judge_dev_key.csv").exists()


def test_judge_sheets_wait_until_every_applies_cell_is_filled(fakes, artifacts, h):
    ev = _runs(fakes, h)
    ev.make_sheet("dev")
    h.fill_applies("dev", lambda q: "" if q == "d2" else "Y")
    with pytest.raises(DataValidationError, match="d2"):
        ev.make_sheet("dev")
    assert "아직 채우지 않은 문항이 1개" in ev.compare("dev")  # 비교표는 막히지 않고 이유를 적는다


def test_judge_sheet_shows_applies_but_editing_it_there_changes_nothing(fakes, artifacts, h):
    ev = _runs(fakes, h)
    h.sheets(ev, "dev")
    rows = h.read_csv(artifacts / "judge_dev_j1.csv")[1]
    assert all(r[f"applies_{h.C}"] == "Y" for r in rows)  # 해당 기준 시트 값이 미리 채워져 있다
    h.judge(artifacts, "dev", lambda v, q: "Y")
    h.edit_csv(artifacts / "judge_dev_j1.csv", lambda r: r.update({f"applies_{h.C}": "N"}))  # 답을 본 뒤 고침
    ev.compare("dev")
    assert all(
        r[f"base_{h.C}"] == "Y" for r in h.read_csv(artifacts / "judge_dev.csv")[1]
    )  # 해당 기준 시트 값으로 집계


def test_changing_applies_after_judge_sheets_exist_is_refused(fakes, artifacts, h):
    ev = _runs(fakes, h)
    h.sheets(ev, "dev")
    h.fill_applies("dev", lambda q: "N" if q == "d1" else "Y")  # 판정자 시트를 만든 뒤 바꿈
    with pytest.raises(DataValidationError, match="해당 기준"):
        ev.compare("dev")
    with pytest.raises(DataValidationError, match="해당 기준"):
        ev.make_sheet("dev")
    (artifacts / "judge_dev_applies.lock.json").unlink()  # 합의한 뒤 잠금을 풀면 다시 진행된다
    ev.make_sheet("dev")
    ev.compare("dev")


def test_overlap_compares_answer_cells_only(fakes, artifacts, h):
    ev = h.evaluator(fakes, overlap_count=3)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    h.sheets(ev, "dev")
    h.judge(artifacts, "dev", lambda v, q: "Y")
    h.edit_csv(artifacts / "judge_dev_j2.csv", lambda r: r.update({f"applies_{h.C}": "N"}))  # 해당 기준 칸만 다름
    report = ev.compare("dev")
    assert "일치 3 / 비교 3, 다른 칸 0" in report and not (artifacts / "judge_dev_consensus.csv").exists()
