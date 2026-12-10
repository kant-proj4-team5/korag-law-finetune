"""전체 흐름 테스트 (계약 관리자 관리): 조립한 앱이 처음부터 끝까지 오류 없이 도는지. 성능은 보지 않는다.

데이터는 목업(가상 고정 데이터), 모델은 mock. 나머지 모듈은 create_*() 가 돌려주는 '지금 구현'을 그대로 쓴다.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from app import cli, deliverables, wiring
from app.api import create_app
from common.io import artifacts_dir, read_jsonl


def _app(mock_data, count):
    return wiring.build(count, version="mock", tracing=False, data_provider=mock_data)


def test_api_end_to_end(mock_data, count):
    a = _app(mock_data, count)
    with TestClient(create_app(a), raise_server_exceptions=False) as c:
        assert c.get("/health").json()["model_version"] == "mock"
        r = c.post("/query", json={"question": mock_data.load_items("dev")[0].question})
        assert r.status_code == 200 and r.json()["status"] == "answered" and r.json()["sources"]
        assert c.post("/query", json={"question": "zzzz qqqq"}).json()["status"] == "no_context"
        r = c.post("/query", json={"question": "   "})  # 공백만 → 입력 오류, 응답 형식은 QueryResponse
        assert r.status_code == 422 and r.json()["error_code"] == "invalid_input"
        assert c.post("/query", json={"question": "a", "extra": 1}).status_code == 422


def test_unexpected_error_keeps_response_format(mock_data, count, monkeypatch):
    a = _app(mock_data, count)
    monkeypatch.setattr(a.qa, "answer", lambda req: (_ for _ in ()).throw(KeyError("버그")))
    with TestClient(create_app(a), raise_server_exceptions=False) as c:
        r = c.post("/query", json={"question": "질문"})
    assert r.status_code == 500 and r.json()["error_code"] == "internal"


def test_evaluation_and_finetune_data_end_to_end(mock_data, count):
    a = _app(mock_data, count)
    for stage in ("dev", "final"):
        for version in ("mock",):
            a.evaluator.run(stage, version)
        a.evaluator.make_sheet(stage)
        a.evaluator.compare(stage)
    summary = cli.build_sft_data(a.data, a.generator, count)
    assert summary["sft"] == len(mock_data.load_items("train")) and summary["preference_pairs"] >= 3
    rows = read_jsonl(artifacts_dir("finetune", "sft_train.jsonl"))
    assert [m["role"] for m in rows[0]["messages"]] == ["system", "user", "assistant"]
    item = json.loads(artifacts_dir("finetune", "comparison_item.json").read_text(encoding="utf-8"))
    assert item["qid"] == mock_data.load_eval_items("dev")[0].qid
    assert item["eval_items_sha256"] == deliverables.eval_items_hash(mock_data)  # 학습 전 고정 증명용


def test_deliverables_check_runs():
    checks = deliverables.check_all()
    assert checks and all(c.ok in (True, False, None) for c in checks)


def test_prepare_data_does_not_need_corpus(monkeypatch):
    """prepare-data 는 코퍼스가 아직 없어도 실행된다 (검색기를 만들지 않음)."""
    import data
    from common.errors import IndexNotReadyError

    class NotPrepared(data.MockDataProvider):
        def load_corpus(self):
            raise IndexNotReadyError("아직 준비 전")

        def prepare(self):
            return {"prepared": True}

    monkeypatch.setattr(data, "create_data_provider", NotPrepared)
    cli.main(["prepare-data"])  # 예외가 나면 실패


def test_eval_search_commands_save_results_and_report(monkeypatch, isolated_artifacts, capsys):
    """검색 비교 명령: 최종 문항 검색 결과를 이름별로 저장하고(같은 이름이면 다시 검색하지 않음) 비교표를 만든다."""
    import data

    monkeypatch.setattr(data, "create_data_provider", data.MockDataProvider)
    monkeypatch.setenv("RETRIEVAL_VECTOR", "false")  # .env 의 벡터 · 리랭커 설정을 테스트가 쓰지 않게 (main 이 .env 를 읽음)
    monkeypatch.setenv("RETRIEVAL_RERANK", "false")

    cli.main(["eval-search", "--name", "bm25"])
    assert (isolated_artifacts / "eval" / "search" / "bm25.jsonl").exists()
    assert "'resumed': False" in capsys.readouterr().out
    cli.main(["eval-search", "--name", "bm25"])
    assert "'resumed': True" in capsys.readouterr().out

    cli.main(["eval-search-compare"])
    assert (isolated_artifacts / "eval" / "report_search.md").exists()


def test_deliverables_do_not_report_false_done(monkeypatch, isolated_artifacts):
    """준비 안 된 것을 '완료'로 표시하지 않는다."""
    import data
    from common.errors import IndexNotReadyError

    class NotPrepared(data.MockDataProvider):
        def load_corpus(self):
            raise IndexNotReadyError("아직 준비 전")

    monkeypatch.setattr(data, "create_data_provider", NotPrepared)
    ev = isolated_artifacts / "eval"
    ev.mkdir(parents=True)
    (ev / "dev_base.jsonl").write_text(json.dumps({"qid": "1", "status": "error", "retrieved_ids": []}) + "\n", encoding="utf-8")
    ft = isolated_artifacts / "finetune"
    ft.mkdir()
    (ft / "submission.json").write_text(json.dumps({"sha": "a" * 40}), encoding="utf-8")
    (ft / "restore_record.json").write_text(json.dumps({"sha": "b" * 40, "match": True}), encoding="utf-8")
    got = {c.item: c.ok for c in deliverables.check_all()}
    assert got["검색 실제 구현"] is False  # 코퍼스가 없으면 구현 여부를 확인할 수 없음
    assert got["개발 문항 기본 모델 답변"] is False  # 전부 실패한 실행은 완료가 아님
    assert got["새 Colab 에서 제출 SHA 로 복원, 답변 일치"] is False  # 복원한 SHA ≠ 제출 SHA


def test_deliverables_count_not_applicable_criteria_as_judged(isolated_artifacts):
    """최종 직접 판정 수: 해당 없는 기준('-')이 있어도 판정을 끝낸 문항으로 세고, 빈칸(판정 전)이 있으면 세지 않는다."""
    import csv

    from common.constants import MIN_FINAL_JUDGED
    from evaluation import CRITERIA

    first, second = list(CRITERIA)[:2]
    cols = [f"{v}_{c}" for v in ("base", "sft") for c in CRITERIA]
    rows = [dict.fromkeys(cols, "Y") for _ in range(MIN_FINAL_JUDGED + 1)]
    for r in rows[1:]:
        r[f"base_{second}"] = r[f"sft_{second}"] = "-"  # 평가 모듈이 judge_final.csv 에 적는 '해당 없음'
    rows[-1][f"sft_{first}"] = ""  # 판정 전
    ev = isolated_artifacts / "eval"
    ev.mkdir(parents=True)
    with (ev / "judge_final.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["qid", *cols])
        w.writeheader()
        w.writerows({"qid": str(i), **r} for i, r in enumerate(rows))
    check = next(c for c in deliverables.check_all() if c.item == f"서로 다른 {MIN_FINAL_JUDGED}문항 이상 원문 대조")
    assert check.ok is True and f"문항 {MIN_FINAL_JUDGED}개" in check.detail
