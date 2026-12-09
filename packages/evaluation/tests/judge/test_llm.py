"""LLM 심판 판정: 해당 기준 → 답변 판정 → 검수 문항 → 판정 시트, 비교표의 사람 값 우선 · 일치율, 기준 판정 파일."""

import json
import logging
import re
import shutil

import pytest

from common.errors import DataValidationError
from evaluation.criteria import ALWAYS_APPLIES, CRITERIA
from evaluation.files import file_sha256, key_path, run_path
from evaluation.judge import llm as llm_module, review as review_module
from evaluation.judge.llm import CachedResponse, judge_stage, make_answer_parser, parse_applies, team_standard
from evaluation.judge.standard import export_standard, merge_responses
from evaluation.record import RunRecord
from evaluation.report import report as report_module
from evaluation.report.report import build_report

ANSWER = re.compile(r"\[답\]\n(.*)")


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(llm_module, "RETRY_WAIT_SEC", 0.0)


class FakeJudge:
    """요청을 읽고 정해 둔 판정을 돌려준다. verdict(답 본문) → 'Y'/'N', fail 에 든 qid 의 답변 판정은 실패한다.

    답변 판정 요청에는 답이 하나만 들어 있어야 한다 (라벨 · 다른 답이 보이면 실패시킨다).
    """

    def __init__(self, verdict=lambda answer: "Y", fail=(), model="fake-judge-2026-12-05"):
        self.verdict = verdict
        self.fail = set(fail)
        self.model = model
        self.requests = []

    def key(self):
        return {"model": self.model, "base_url": "http://fake"}

    def complete(self, messages):
        user = messages[-1]["content"]
        self.requests.append(user)
        if "[답]" not in user:  # 해당 기준 요청
            return json.dumps({c: "Y" if c == "c2_conditions" else "N" for c in CRITERIA} | {"reason": "원문 확인"})
        if any(f"질문 {q}\n" in user for q in self.fail):
            raise RuntimeError("HTTP 500: fake")
        (answer,) = ANSWER.findall(user)
        out = {c: self.verdict(answer) for c in CRITERIA} | {"reason": "이유", "evidence_sentence": "개발 원문 1쪽"}
        return "결과입니다\n" + json.dumps(out, ensure_ascii=False)


def _runs(fakes, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    return ev


def _sheet(h, artifacts):
    return h.read_csv(artifacts / "judge_dev_llm.csv")


def _review_all(h, artifacts, value):
    """검수 문항의 모든 응답 답 · 해당 기준 칸에 value 를 적는다."""

    def fill(row):
        if row["review_target"] != "Y":
            return
        for c in CRITERIA:
            if row[f"applies_{c}"] == "Y":
                for lab in "AB":
                    if row[f"{lab}_status"] == "ok":
                        row[f"review_{lab}_{c}"] = value

    h.edit_csv(artifacts / "judge_dev_llm.csv", fill)


def test_llm_judge_fills_applies_without_answers_then_judges_blinded(fakes, artifacts, h):
    _runs(fakes, h)
    judge = FakeJudge()
    summary = judge_stage("dev", judge, workers=2)
    assert (summary.judged, summary.answers_ok, summary.answers_failed, summary.review) == (3, 3, 0, 3)
    applies_requests = [r for r in judge.requests if "[답]" not in r]
    assert len(applies_requests) == 3 and not any(
        "base 답" in r or "sft 답" in r for r in applies_requests
    )  # 모델 답 없이 정한다
    _, applies = h.read_csv(artifacts / "judge_dev_applies.csv")
    for row in applies:
        expected = {c: "Y" if c in ALWAYS_APPLIES or c == "c2_conditions" else "N" for c in CRITERIA}
        assert {c: row[f"applies_{c}"] for c in CRITERIA} == expected
    assert (artifacts / "judge_dev_applies.lock.json").exists()
    header, rows = _sheet(h, artifacts)
    assert not [c for c in header if "base" in c or "sft" in c]  # 모델명 가림
    key = h.key(artifacts, "dev")
    for row in rows:
        assert row["review_target"] == "Y" and row["evidence_sentence"] == "개발 원문 1쪽"
        for lab in key[row["qid"]]:
            assert row[f"judge_{lab}_c1_core"] == "Y" and row[f"judge_{lab}_c3_values"] == ""  # 해당 없음은 빈칸


def test_llm_judge_reuses_saved_responses(fakes, artifacts, h):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    again = FakeJudge()
    assert judge_stage("dev", again).called == 0 and not again.requests


def _copy_runs(src, dest):
    """실행 결과만 다른 실행 폴더로 복사한다 (에포크 폴더마다 A · B-1 을 복사해 두는 것과 같다)."""
    (dest / "eval").mkdir(parents=True)
    for p in src.glob("dev_*"):
        shutil.copy2(p, dest / "eval" / p.name)


def test_other_run_folder_reuses_imported_responses_and_progress_is_logged(
    fakes, artifacts, h, tmp_path, monkeypatch, caplog
):
    _runs(fakes, h)
    with caplog.at_level(logging.INFO, logger="evaluation.progress"):
        judge_stage("dev", FakeJudge())
    assert "해당 기준 3/3 (100%)" in caplog.text and "답변 판정 6/6 (100%)" in caplog.text
    other = tmp_path / "e2"
    _copy_runs(artifacts, other)
    monkeypatch.setenv("ARTIFACTS_DIR", str(other))
    again = FakeJudge()
    summary = judge_stage("dev", again, shared=[artifacts, other / "eval"])
    assert summary.imported == 9  # 해당 기준 3 + 답변 6, 자기 폴더는 건너뛴다
    assert summary.called == 0 and not again.requests  # 가져온 응답의 요청은 다시 부르지 않는다
    assert judge_stage("dev", FakeJudge(), shared=[artifacts]).imported == 0  # 이미 있는 응답은 덧붙이지 않는다


def test_llm_judge_failure_is_blank_and_review_waits(fakes, artifacts, h):
    _runs(fakes, h)
    summary = judge_stage("dev", FakeJudge(fail={"d2"}))
    assert (summary.answers_failed, summary.review) == (1, None)
    row = next(r for r in _sheet(h, artifacts)[1] if r["qid"] == "d2")
    assert "RuntimeError" in row["judge_error"] and row["judge_A_c1_core"] == ""
    assert "판정 미완료 1" in build_report("dev")  # 실패를 N 으로 세지 않는다
    retry = FakeJudge()
    summary = judge_stage("dev", retry)
    assert summary.review == 3 and summary.called == 2  # 실패한 요청(d2 의 답 두 개)만 다시 부른다


def test_report_prefers_review_values_and_reports_agreement(fakes, artifacts, h, monkeypatch):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    _review_all(h, artifacts, "N")  # 심판은 모두 Y, 사람은 모두 N
    report = build_report("dev")
    assert "검수 끝남 3 / 3" in report and "| c1_core | 0 / 0 | 확인 안 됨 | 0 / 6 | 0.00 | 비교 칸 부족 |" in report
    assert "fake-judge-2026-12-05" in report
    assert "### 사람-fake-judge-2026-12-05 일치율" in report and "fake-judge-2026-12-05 값만으로 판정한 문항" in report
    assert "의 값으로 정했다" not in report  # 비교 칸 부족은 미달이 아니다
    monkeypatch.setattr(report_module, "AGREEMENT_MIN_CELLS", 1)
    report = build_report("dev")
    assert "| c1_core | 0 / 0 | 확인 안 됨 | 0 / 6 | 0.00 | 미달 |" in report
    # 미달 기준은 결론의 최종 선정 바로 아래에 조건 한 줄로 붙는다
    selection = report[report.index("### 최종 선정") :]
    assert selection.splitlines()[2].startswith("c1_core")
    assert "는 사람-fake-judge-2026-12-05 일치율이 기준에 못 미쳤지만 fake-judge-2026-12-05 의 값으로 정했다." in selection.splitlines()[2]
    _, rows = h.read_csv(artifacts / "judge_dev.csv")
    assert all(r["base_c1_core"] == "N" and r["judges"] == "fake-judge-2026-12-05 + 검수" for r in rows)
    _review_all(h, artifacts, "Y")  # 사람도 모두 Y 면 판단 라벨에 심판 모델 이름이 붙는다
    assert "| c1_core | 0 / 0 | 확인 안 됨 | 6 / 6 | 1.00 | fake-judge-2026-12-05 값 사용 |" in build_report("dev")


def test_review_values_survive_rejudging(fakes, artifacts, h):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    h.edit_csv(artifacts / "judge_dev_llm.csv", lambda r: r.update(review_A_c1_core="N", note="원문 확인"))
    before = {r["qid"]: r for r in _sheet(h, artifacts)[1]}
    judge_stage("dev", FakeJudge())
    for row in _sheet(h, artifacts)[1]:
        assert row["review_A_c1_core"] == "N" and row["note"] == "원문 확인"
        assert row["A_answer"] == before[row["qid"]]["A_answer"]


def test_review_sample_takes_discordant_items_first(fakes, artifacts, h, monkeypatch):
    monkeypatch.setattr(review_module, "REVIEW_DISCORDANT", 1)
    monkeypatch.setattr(review_module, "REVIEW_OTHERS", 1)
    _runs(fakes, h)
    judge_stage("dev", FakeJudge(verdict=lambda answer: "N" if answer == "base 답 d3" else "Y"))
    meta = json.loads((artifacts / "judge_dev_llm.json").read_text(encoding="utf-8"))
    assert len(meta["review_qids"]) == 2 and "d3" in meta["review_qids"]


def test_report_waits_until_review_is_finished(fakes, artifacts, h, monkeypatch):
    monkeypatch.setattr(report_module, "AGREEMENT_MIN_CELLS", 1)
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    h.edit_csv(artifacts / "judge_dev_llm.csv", lambda r: r.update(review_A_c1_core="Y") if r["qid"] == "d1" else None)
    report = build_report("dev")  # 한 칸만 검수해 1 / 1 로 일치해도 판단하지 않는다
    assert "검수 끝남 0 / 3" in report and "| c1_core | 0 / 0 | 확인 안 됨 | 1 / 1 | 1.00 | 검수 진행 중 |" in report


def test_agreement_counts_review_items_only_and_splits_discordant(fakes, artifacts, h, monkeypatch):
    monkeypatch.setattr(review_module, "REVIEW_DISCORDANT", 1)
    monkeypatch.setattr(review_module, "REVIEW_OTHERS", 1)
    monkeypatch.setattr(report_module, "AGREEMENT_MIN_CELLS", 1)
    _runs(fakes, h)
    judge_stage("dev", FakeJudge(verdict=lambda answer: "N" if answer == "base 답 d3" else "Y"))
    meta = json.loads((artifacts / "judge_dev_llm.json").read_text(encoding="utf-8"))
    assert meta["review_discordant"] == ["d3"]
    outside = next(q for q in ("d1", "d2", "d3") if q not in meta["review_qids"])
    _review_all(h, artifacts, "Y")
    h.edit_csv(  # 검수 문항 밖에 적은 값은 최종 판정에만 쓰고 일치율에는 넣지 않는다
        artifacts / "judge_dev_llm.csv", lambda r: r.update(review_A_c1_core="N") if r["qid"] == outside else None
    )
    report = build_report("dev")
    assert "| c1_core | 1 / 2 | 0.50 | 2 / 2 | 1.00 | 미달 |" in report  # d3 의 base 답만 심판(N) 과 사람(Y) 이 다르다


def test_llm_judge_refuses_a_different_judge_after_review_is_chosen(fakes, artifacts, h):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    with pytest.raises(DataValidationError, match="심판"):
        judge_stage("dev", FakeJudge(model="other-judge"))


def _rewrite_answers(stage, run, fn):
    path = run_path(stage, run)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        r["answer"] = fn(r["answer"])
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def test_changed_sft_answers_reuse_other_verdicts_but_refuse_stale_review(fakes, artifacts, h):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    _rewrite_answers("dev", "sft", lambda a: a.replace("sft 답", "sft 새 답"))
    with pytest.raises(DataValidationError, match="답이 바뀌었습니다"):
        judge_stage("dev", FakeJudge())
    meta_path = artifacts / "judge_dev_llm.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta_path.write_text(json.dumps(meta | {"review_qids": None}), encoding="utf-8")
    again = FakeJudge()
    assert judge_stage("dev", again).review == 3
    assert len(again.requests) == 3 and all("sft 새 답" in r for r in again.requests)  # base 답은 저장된 판정을 쓴다


def test_report_explains_missing_key(fakes, artifacts, h):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    key_path("dev").unlink()
    with pytest.raises(DataValidationError, match="대응표"):
        build_report("dev")


def test_parsers_reject_missing_fields():
    with pytest.raises(ValueError, match="c2_conditions"):
        parse_applies('{"c3_values": "Y"}')
    parse = make_answer_parser(["c1_core", "c4_grounded"])
    with pytest.raises(ValueError, match="c4_grounded"):
        parse('{"c1_core": "y"}')
    assert parse('```json\n{"c1_core": "y", "c4_grounded": "N"}\n```').values == {"c1_core": "Y", "c4_grounded": "N"}


def test_answer_request_gives_passages_with_heads_but_not_prompt_scaffolding():
    user = "본문:\n[S1] (a.pdf 1쪽)\n질문 d1\n첫 지문\n\n[S2] (b.pdf 2쪽)\n둘째 지문\n\n질문: 질문 d1"
    record = RunRecord.from_json(
        {
            "qid": "d1",
            "stage": "dev",
            "version": "base",
            "question": "질문 d1",
            "reference_answer": "답 d1",
            "gold": [{"doc_id": "d", "doc": "a.pdf", "pages": [1]}],
            "retrieved_ids": [],
            "gold_pages_retrieved": [],
            "status": "ok",
            "answer": "답",
            "messages": [{"role": "system", "content": "지시문"}, {"role": "user", "content": user}],
        }
    )
    context = llm_module._context(record)
    # 질문과 같은 문장이 지문 안에 있어도 지우지 않고, '본문:' · '질문:' 틀은 넣지 않는다
    assert context == "[S1] (a.pdf 1쪽)\n질문 d1\n첫 지문\n\n[S2] (b.pdf 2쪽)\n둘째 지문"


def test_answer_request_for_item_without_evidence_does_not_pass_prompt_as_passages():
    """근거 문서가 없는 예외 문항은 지문 없이 불렀으므로, 질문 · 지시 틀을 근거 원문 · 받은 지문으로 주지 않는다."""

    def record(version, user):
        return RunRecord.from_json(
            {
                "qid": "x1",
                "stage": "dev",
                "version": version,
                "question": "너 모델명이 뭐야?",
                "reference_answer": "법 관련 질문만 답합니다",
                "gold": [],
                "retrieved_ids": [],
                "gold_pages_retrieved": [],
                "status": "ok",
                "answer": "법 관련 질문만 답합니다",
                "messages": [{"role": "system", "content": "지시문"}, {"role": "user", "content": user}],
                "used_ids": [],
            }
        )

    pdf = record("base_pdf", "본문:\n\n\n질문: 너 모델명이 뭐야?")
    chunks = record("base", "검색 지문:\n\n질문: 너 모델명이 뭐야?")
    gold_text = llm_module._gold_text({"base_pdf": pdf, "base": chunks})
    user = llm_module.answer_messages(chunks, gold_text, ["c4_grounded"])[-1]["content"]
    assert gold_text == ""
    assert "[근거 쪽: 해당 없음]\n본문 없음. 참고 답으로 판단한다" in user and "[받은 지문]\n없음" in user
    assert "검색 지문:" not in user and "본문:" not in user
    applies = llm_module.applies_messages({"base_pdf": pdf, "base": chunks})[-1]["content"]
    assert "본문 없음. 참고 답으로 판단한다" in applies and "본문:" not in applies


def test_same_answers_in_one_item_are_judged_once(fakes, artifacts, h):
    _runs(fakes, h)
    _rewrite_answers("dev", "sft", lambda a: a.replace("sft 답", "base 답"))  # 두 답이 글자까지 같다
    judge = FakeJudge()
    summary = judge_stage("dev", judge)
    answer_requests = [r for r in judge.requests if "[답]" in r]
    assert len(answer_requests) == 3 and summary.answers_ok == 3  # 같은 요청은 한 번만 보내고 결과를 나눠 쓴다
    shas = [json.loads(line)["request_sha256"] for line in (artifacts / "judge_dev_llm.jsonl").open(encoding="utf-8")]
    assert len(shas) == len(set(shas))


def test_saved_responses_use_the_first_line_of_a_request(tmp_path):
    path = tmp_path / "judge_dev_llm.jsonl"
    rows = [
        {"request_sha256": "a", "kind": "answers", "qid": "1", "content": "첫 응답"},
        {"request_sha256": "a", "kind": "answers", "qid": "1", "content": "둘째 응답"},
    ]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    cache = llm_module._Cache(path)
    cache.put("a", "answers", "1", "셋째 응답")
    assert cache.get("a") == "첫 응답"  # 다른 폴더로 가져갈 때(첫 줄)와 같은 판정
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2  # 있는 요청은 다시 적지 않는다


def test_standard_file_gives_every_folder_the_same_verdicts(fakes, artifacts, h, tmp_path, monkeypatch):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge(verdict=lambda a: "N"))
    standard = tmp_path / "standard" / "judge_dev_standard.jsonl"
    s = export_standard([artifacts.parent], "dev", standard)
    assert (s.total, s.added, dict(s.kinds), s.conflicts) == (9, 9, {"applies": 3, "answers": 6}, ())

    other = tmp_path / "teammate"
    _copy_runs(artifacts, other)
    monkeypatch.setenv("ARTIFACTS_DIR", str(other))
    again = FakeJudge(verdict=lambda a: "Y")  # 다시 부르면 다른 판정이 나오는 심판
    summary = judge_stage("dev", again, standard=standard)
    assert (summary.from_standard, summary.called) == (9, 0) and not again.requests
    _, rows = h.read_csv(other / "eval" / "judge_dev_llm.csv")
    key = h.key(other / "eval", "dev")
    assert all(row[f"judge_{lab}_c1_core"] == "N" for row in rows for lab in key[row["qid"]])


def test_standard_file_refuses_a_folder_judged_without_it(fakes, artifacts, h, tmp_path, monkeypatch):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge(verdict=lambda a: "N"))
    standard = tmp_path / "judge_dev_standard.jsonl"
    export_standard([artifacts.parent], "dev", standard)
    other = tmp_path / "teammate"
    _copy_runs(artifacts, other)
    monkeypatch.setenv("ARTIFACTS_DIR", str(other))
    judge_stage("dev", FakeJudge(verdict=lambda a: "Y"))  # 기준 없이 따로 판정한 폴더
    with pytest.raises(DataValidationError, match="기준 판정 파일과 다른 심판 응답이 6건"):
        judge_stage("dev", FakeJudge(), standard=standard)
    with pytest.raises(FileNotFoundError):
        judge_stage("dev", FakeJudge(), standard=tmp_path / "없는 파일.jsonl")


def test_merge_keeps_the_base_then_the_earliest_response():
    def row(sha, content, at):
        return CachedResponse(sha, "answers", sha, content, at)

    base = [row("a", "기준", "2026-12-01")]
    folder1 = [row("a", "다른 판정", "2026-11-30"), row("b", "늦은 판정", "2026-12-03"), row("b", "같은 폴더 둘째", "2026-12-04")]
    folder2 = [row("b", "이른 판정", "2026-12-02"), row("c", "새 판정", "2026-12-05")]
    rows, conflicts = merge_responses(base, [folder1, folder2])
    assert [(r.request_sha256, r.content) for r in rows] == [("a", "기준"), ("b", "이른 판정"), ("c", "새 판정")]
    assert sorted(conflicts) == ["a", "b"]


def test_export_refuses_to_overwrite_and_extends_the_base(fakes, artifacts, h, tmp_path):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    out = tmp_path / "judge_dev_standard.jsonl"
    export_standard([artifacts], "dev", out)
    with pytest.raises(DataValidationError, match="이미 있습니다"):
        export_standard([artifacts], "dev", out)
    s = export_standard([artifacts], "dev", out, base=out)
    assert (s.total, s.from_base, s.added) == (9, 9, 0)


def _teammate(artifacts, tmp_path, monkeypatch, name="teammate"):
    """같은 A · B-1 · B-2 답을 가진 다른 실행 폴더로 옮겨 간다."""
    other = tmp_path / name
    _copy_runs(artifacts, other)
    monkeypatch.setenv("ARTIFACTS_DIR", str(other))
    return other / "eval"


def _standard(artifacts, tmp_path, verdict):
    judge_stage("dev", FakeJudge(verdict=verdict))
    out = tmp_path / "judge_dev_standard.jsonl"
    export_standard([artifacts.parent], "dev", out)
    return out


def test_standard_file_refuses_a_different_judge(fakes, artifacts, h, tmp_path, monkeypatch):
    _runs(fakes, h)
    standard = _standard(artifacts, tmp_path, lambda a: "N")
    _teammate(artifacts, tmp_path, monkeypatch)
    with pytest.raises(DataValidationError, match="EVAL_JUDGE_MODEL"):  # 해시가 하나도 안 맞아 전부 새로 판정하게 된다
        judge_stage("dev", FakeJudge(model="other-judge"), standard=standard)
    rows = [json.loads(line) for line in standard.read_text(encoding="utf-8").splitlines()]
    assert all(r["judge"]["model"] == "fake-judge-2026-12-05" for r in rows)
    old = tmp_path / "old_standard.jsonl"  # 심판을 적기 전에 내보낸 파일
    old.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "judge"}) + "\n" for r in rows), "utf-8")
    with pytest.raises(DataValidationError, match="없음"):
        judge_stage("dev", FakeJudge(), standard=old)


def test_standard_file_refuses_an_applies_sheet_judged_without_it(fakes, artifacts, h, tmp_path, monkeypatch):
    _runs(fakes, h)
    standard = _standard(artifacts, tmp_path, lambda a: "N")
    other = _teammate(artifacts, tmp_path, monkeypatch)
    judge_stage("dev", FakeJudge())

    def flip_c3(row):
        if row["qid"] == "d1":
            row["applies_c3_values"] = "Y"

    h.edit_csv(other / "judge_dev_applies.csv", flip_c3)  # 따로 정한 해당 기준이 남은 시트
    (other / "judge_dev_llm.jsonl").unlink()  # 판정 기록만 옮긴 경우
    with pytest.raises(DataValidationError, match="해당 기준이 기준 판정 파일과 다른 문항이 1개"):
        judge_stage("dev", FakeJudge(), standard=standard)


def test_standard_rejudge_keeps_review_items_but_recounts_discordant(fakes, artifacts, h, tmp_path, monkeypatch):
    _runs(fakes, h)
    standard = _standard(artifacts, tmp_path, lambda a: "Y")  # 기준: B-1 · B-2 모두 충족, 갈린 문항 없음
    other = _teammate(artifacts, tmp_path, monkeypatch)
    judge_stage("dev", FakeJudge(verdict=lambda a: "N" if a == "base 답 d3" else "Y"))  # 혼자 판정: d3 가 갈림
    before = json.loads((other / "judge_dev_llm.json").read_text(encoding="utf-8"))
    assert before["review_discordant"] == ["d3"]
    for name in ("judge_dev_llm.jsonl", "judge_dev_applies.csv", "judge_dev_applies.lock.json"):
        (other / name).unlink()
    summary = judge_stage("dev", FakeJudge(), standard=standard)
    after = json.loads((other / "judge_dev_llm.json").read_text(encoding="utf-8"))
    assert summary.called == 0 and summary.from_standard == 9
    assert after["review_qids"] == before["review_qids"] and after["review_discordant"] == []


def test_export_refuses_missing_folders_and_mixed_judges(fakes, artifacts, h, tmp_path, monkeypatch):
    _runs(fakes, h)
    judge_stage("dev", FakeJudge())
    with pytest.raises(FileNotFoundError, match="실행 폴더가 아닙니다"):
        export_standard([artifacts.parent, tmp_path / "없는 폴더"], "dev", tmp_path / "out.jsonl")
    _teammate(artifacts, tmp_path, monkeypatch)
    judge_stage("dev", FakeJudge(model="other-judge"))
    with pytest.raises(DataValidationError, match="심판이 하나가 아니거나"):
        export_standard([artifacts.parent, tmp_path / "teammate"], "dev", tmp_path / "out.jsonl")


def test_team_standard_uses_only_the_pinned_file(tmp_path):
    team = tmp_path / "judge_standard" / "judge_dev_standard.jsonl"
    team.parent.mkdir()
    team.write_text('{"request_sha256": "a"}\n', encoding="utf-8")
    paths, pinned = {"dev": team}, {"dev": file_sha256(team)}
    assert team_standard("dev", paths=paths, pinned=pinned) == team  # 주지 않으면 팀 기준 자리
    moved = tmp_path / "받은 파일.jsonl"
    moved.write_bytes(team.read_bytes())
    assert team_standard("dev", moved, paths=paths, pinned=pinned) == moved  # 자리가 달라도 내용이 같으면 쓴다
    other = tmp_path / "other.jsonl"
    other.write_text('{"request_sha256": "b"}\n', encoding="utf-8")
    with pytest.raises(DataValidationError, match="팀 기준 판정 파일이 아닙니다"):
        team_standard("dev", other, paths=paths, pinned=pinned)
    team.unlink()
    with pytest.raises(FileNotFoundError, match="팀 기준 판정 파일이 없습니다"):
        team_standard("dev", paths=paths, pinned=pinned)
    assert team_standard("final", paths=paths, pinned=pinned) is None  # 팀 기준이 없는 단계
    assert team_standard("final", other, paths=paths, pinned=pinned) == other
