"""2단계 판정 시트: 모델명 가림, 판정 계획, 이전 판정 옮기기."""

import json

import pytest

from common.errors import DataValidationError


def test_sheet_hides_model_names_and_key_maps_labels_back(fakes, artifacts, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    h.sheets(ev, "dev")
    header, rows = h.read_csv(artifacts / "judge_dev_j1.csv")
    assert not [c for c in header if "base" in c or "sft" in c]
    key = h.key(artifacts, "dev")
    for r in rows:
        for lab, v in key[r["qid"]].items():
            assert r[f"{lab}_answer"] == f"{v} 답 {r['qid']}"


def test_final_sheet_uses_fixed_sample_and_overlap(fakes, artifacts, h):
    ev = h.evaluator(fakes, overlap_count=2, final_judged_count=4)
    ev.run("final", "base")
    ev.run("final", "sft")
    h.sheets(ev, "final")
    plan = json.loads((artifacts / "judge_final_plan.json").read_text(encoding="utf-8"))
    order = [f"f{i}" for i in range(1, 7)]
    assert len(plan["judged_qids"]) == 4 and plan["judged_qids"] == [q for q in order if q in plan["judged_qids"]]
    assert len(plan["overlap_qids"]) == 2 and set(plan["overlap_qids"]) <= set(plan["judged_qids"])
    j1 = {r["qid"] for r in h.read_csv(artifacts / "judge_final_j1.csv")[1]}
    j2 = {r["qid"] for r in h.read_csv(artifacts / "judge_final_j2.csv")[1]}
    assert j1 & j2 == set(plan["overlap_qids"]) and j1 | j2 == set(plan["judged_qids"]) and len(j1) == len(j2) == 3
    ev.make_sheet("final")
    assert (
        json.loads((artifacts / "judge_final_plan.json").read_text(encoding="utf-8")) == plan
    )  # 다시 만들어도 같은 계획


def test_sheet_keeps_judgments_when_a_version_is_added(fakes, artifacts, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    h.sheets(ev, "dev")
    h.judge(artifacts, "dev", lambda v, q: "Y")
    h.edit_csv(artifacts / "judge_dev_j1.csv", lambda r: r.update(note="근거 확인"))
    ev.run("dev", "sft")
    ev.make_sheet("dev")
    key = h.key(artifacts, "dev")
    for s in ("j1", "j2"):
        for r in h.read_csv(artifacts / f"judge_dev_{s}.csv")[1]:
            by_version = {v: r[f"{lab}_{h.C}"] for lab, v in key[r["qid"]].items()}
            assert by_version == {"base": "Y", "sft": ""} and r[f"applies_{h.C}"] == "Y"
            if s == "j1":
                assert r["note"] == "근거 확인"


def test_sheet_leaves_out_mock_when_real_runs_exist(fakes, artifacts, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "mock")
    ev.run("dev", "base")
    h.sheets(ev, "dev")
    assert {v for m in h.key(artifacts, "dev").values() for v in m.values()} == {"base"}


def test_sheet_rejects_versions_with_different_items(fakes, artifacts, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    lines = (artifacts / "dev_base.jsonl").read_text(encoding="utf-8").splitlines()
    (artifacts / "dev_sft.jsonl").write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")  # 순서가 다른 실행
    with pytest.raises(DataValidationError, match="문항 목록"):
        ev.make_sheet("dev")


def test_sheet_refuses_to_drop_judgments_when_key_is_missing(fakes, artifacts, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    h.sheets(ev, "dev")
    h.judge(artifacts, "dev", lambda v, q: "Y")
    (artifacts / "judge_dev_key.csv").unlink()
    with pytest.raises(DataValidationError, match="옮길 수 없습니다"):
        ev.make_sheet("dev")


def test_sheet_refuses_rows_whose_qid_was_changed(fakes, artifacts, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    h.sheets(ev, "dev")
    h.judge(artifacts, "dev", lambda v, q: "Y")
    h.edit_csv(artifacts / "judge_dev_j1.csv", lambda r: r.update(qid="x" + r["qid"]))  # 엑셀이 qid 를 바꾼 경우
    with pytest.raises(DataValidationError, match="옮길 수 없습니다"):
        ev.make_sheet("dev")
