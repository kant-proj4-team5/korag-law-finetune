"""2단계 판정 합치기: 값 검사, 겹쳐 판정 · 합의, cp949 시트."""

import json

import pytest

from common.errors import DataValidationError
from evaluation import CRITERIA


def test_compare_rejects_values_other_than_y_n(fakes, artifacts, h):
    ev = h.dev_runs(fakes)
    h.judge(artifacts, "dev", lambda v, q: "O")
    with pytest.raises(DataValidationError, match="쓸 수 없는 값"):
        ev.compare("dev")


def test_cp949_saved_sheet_is_read(fakes, artifacts, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    h.sheets(ev, "dev")
    h.judge(artifacts, "dev", lambda v, q: "Y")
    for s in ("j1", "j2"):
        path = artifacts / f"judge_dev_{s}.csv"
        path.write_bytes(path.read_text(encoding="utf-8-sig").encode("cp949"))  # 엑셀 'CSV (쉼표로 분리)' 저장
    assert "| 기준 | 설명 | base |" in ev.compare("dev")


def test_overlap_disagreement_waits_for_consensus(fakes, artifacts, h):
    ev = h.dev_runs(fakes, overlap=1)
    q = json.loads((artifacts / "judge_dev_plan.json").read_text(encoding="utf-8"))["overlap_qids"][0]
    h.judge(artifacts, "dev", lambda v, qid: "Y", sheets=("j1",))
    h.judge(artifacts, "dev", lambda v, qid: "N" if (v, qid) == ("base", q) else "Y", sheets=("j2",))
    report = ev.compare("dev")
    assert "일치 0 / 비교 1" in report and "합의 대기 문항 1" in report
    _, conflicts = h.read_csv(artifacts / "judge_dev_consensus.csv")
    # 도우미가 기준마다 같은 값을 채우므로 다른 칸은 기준 수만큼, 모두 그 문항이고 라벨 이름(모델명 아님)이다
    assert len(conflicts) == len(CRITERIA) and {c["qid"] for c in conflicts} == {q}
    assert not any("base" in c["field"] for c in conflicts)
    h.edit_csv(artifacts / "judge_dev_consensus.csv", lambda r: r.update(final="Y"))
    report = ev.compare("dev")
    assert "합의 대기 문항 0" in report and "| 둘 다 충족 | 3 |" in report


def test_consensus_values_are_checked_and_normalized(fakes, artifacts, h):
    ev = h.dev_runs(fakes, overlap=1)
    q = json.loads((artifacts / "judge_dev_plan.json").read_text(encoding="utf-8"))["overlap_qids"][0]
    h.judge(artifacts, "dev", lambda v, qid: "Y", sheets=("j1",))
    h.judge(artifacts, "dev", lambda v, qid: "N" if (v, qid) == ("base", q) else "Y", sheets=("j2",))
    ev.compare("dev")
    h.edit_csv(artifacts / "judge_dev_consensus.csv", lambda r: r.update(final="O"))
    with pytest.raises(DataValidationError, match="쓸 수 없는 값"):
        ev.compare("dev")
    h.edit_csv(artifacts / "judge_dev_consensus.csv", lambda r: r.update(final="y"))  # 소문자도 Y 로
    assert "| 둘 다 충족 | 3 |" in ev.compare("dev")


def test_consensus_is_not_reused_after_labels_change(fakes, artifacts, h):
    ev = h.evaluator(fakes, overlap_count=3)
    ev.run("dev", "base")
    h.sheets(ev, "dev")
    h.judge(artifacts, "dev", lambda v, q: "Y", sheets=("j1",))
    h.judge(artifacts, "dev", lambda v, q: "N", sheets=("j2",))
    ev.compare("dev")
    h.edit_csv(artifacts / "judge_dev_consensus.csv", lambda r: r.update(final="Y"))
    assert "합의 대기 문항 0" in ev.compare("dev")
    ev.run("dev", "sft")
    ev.make_sheet("dev")  # 버전이 늘어 라벨이 다시 섞인다
    assert any(m["A"] == "sft" for m in h.key(artifacts, "dev").values())  # 예전 합의 칸 A_ 가 이제 sft 인 문항이 있다
    h.judge(artifacts, "dev", lambda v, q: "Y", sheets=("j1",))
    h.judge(artifacts, "dev", lambda v, q: "N" if v == "sft" else "Y", sheets=("j2",))  # sft 칸만 다르다
    assert "합의 대기 문항 3" in ev.compare("dev")  # 예전 라벨로 적은 base 합의를 sft 에 쓰지 않는다
