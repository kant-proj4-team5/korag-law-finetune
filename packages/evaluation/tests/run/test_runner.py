"""1단계 실행: 저장 필드, 이어서 실행, 실패 기록, 분리 검사, 실행 결과 읽기."""

import json

import pytest

from common.constants import MAX_NEW_TOKENS
from common.errors import DataValidationError, RetrievalError
from common.types import QAItem
from evaluation.run.runner import PASSAGES_REQUIRED


def test_run_records_inputs_and_gold_location(fakes, artifacts, h):
    h.evaluator(fakes, fakes.Generator(use_first=True)).run("final", "base")
    row = next(r for r in h.rows(artifacts / "final_base.jsonl") if r["qid"] == "f1")  # 근거 1 · 2쪽
    assert row["gold"] == [{"doc_id": "f", "doc": "f.pdf", "pages": [1, 2]}]
    assert row["retrieved_ids"] == ["f-1", "f-2"] and row["gold_pages_retrieved"] == [["f", 1], ["f", 2]]
    assert row["used_ids"] == ["f-1"] and row["dropped_ids"] == ["f-2"] and row["gold_pages_in_input"] == [["f", 1]]
    assert row["model_name"] == "base-model" and row["messages"][1]["role"] == "user"
    meta = json.loads((artifacts / "final_base.meta.json").read_text(encoding="utf-8"))
    assert meta["counts"] == {"ok": 6} and meta["search"]["top_k"] == 2


@pytest.mark.parametrize(("stage", "gold"), [("dev", True), ("final", False)])
def test_run_sends_gold_prompt_only_for_dev_source_pages(fakes, h, stage, gold):
    """dev 는 지정 원문 쪽이라 프롬프트 A(gold=True), final 은 검색 지문이라 B(gold=False) 로 보낸다."""
    gen = fakes.Generator()
    h.evaluator(fakes, gen).run(stage, "base")
    assert gen.calls and set(gen.golds) == {gold}  # 프롬프트 해시 · 생성 호출 모두


def _with_no_evidence_item(fakes):
    """근거 문서가 없는 dev 예외 문항(범위 밖 질문)을 더한 데이터."""
    ex = QAItem(qid="x1", split="dev", sources=[], question="질문 x1", answer="법 관련 질문만 답합니다")
    return fakes.Data([*fakes.Data().items, ex])


def test_run_calls_model_without_passages_for_dev_item_without_evidence(fakes, artifacts, h):
    gen = fakes.Generator()
    summary = h.evaluator(fakes, gen, data=_with_no_evidence_item(fakes)).run("dev", "base")
    row = next(r for r in h.rows(artifacts / "dev_base.jsonl") if r["qid"] == "x1")
    assert summary["ok"] == 4 and gen.calls == 4
    assert row["status"] == "ok" and row["retrieved_ids"] == [] and row["gold"] == [] and row["answer"]


def test_run_records_passages_required_when_generator_refuses_empty_passages(fakes, artifacts, h):
    class Strict(fakes.Generator):  # 계약대로 빈 지문을 ValueError 로 막는 생성기 (Endpoint)
        def generate(self, question, passages, version, *, gold=False, callbacks=None):
            if not passages:
                raise ValueError("passages 가 비어 있습니다")
            return super().generate(question, passages, version, gold=gold, callbacks=callbacks)

    summary = h.evaluator(fakes, Strict(), data=_with_no_evidence_item(fakes)).run("dev", "base")
    row = next(r for r in h.rows(artifacts / "dev_base.jsonl") if r["qid"] == "x1")
    assert summary["total"] == 4 and summary["error"] == 1 and row["error_code"] == PASSAGES_REQUIRED


def test_run_resumes_after_interruption_without_recalling_done_items(fakes, artifacts, h):
    h.evaluator(fakes).run("dev", "base")
    path = artifacts / "dev_base.jsonl"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    path.write_text(first + "\n" + '{"qid": "d2", "sta', encoding="utf-8")  # 두 번째 줄을 쓰다가 끊김
    gen = fakes.Generator()
    summary = h.evaluator(fakes, gen).run("dev", "base")
    assert gen.calls == 2 and summary["total"] == 3 and summary["resumed"] == 1
    assert [r["qid"] for r in h.rows(path)] == ["d1", "d2", "d3"]


def test_run_keeps_failures_and_does_not_retry_them_on_resume(fakes, artifacts, h):
    summary = h.evaluator(fakes, fakes.Generator(fail={("base", "d2")})).run("dev", "base")
    assert summary["total"] == 3 and summary["ok"] == 2 and summary["error"] == 1
    failed = next(r for r in h.rows(artifacts / "dev_base.jsonl") if r["qid"] == "d2")
    assert failed["error_code"] == "model_timeout" and failed["gold_pages_in_input"] is None  # 모르는 값은 None
    gen = fakes.Generator()
    h.evaluator(fakes, gen).run("dev", "base")
    assert gen.calls == 0  # 실패도 기록된 문항이다 → 두 모델의 재시도 횟수가 같다


def test_run_refuses_to_resume_when_items_changed(fakes, h):
    h.evaluator(fakes).run("dev", "base")
    changed = fakes.Data([i for i in fakes.Data().items if i.qid != "d1"])
    with pytest.raises(DataValidationError, match="다릅니다"):
        h.evaluator(fakes, data=changed).run("dev", "base")


def test_resume_refuses_results_made_with_another_prompt(fakes, h):
    h.evaluator(fakes).run("dev", "base")

    class NewPrompt(fakes.Generator):
        def build_messages(self, question, passages, *, gold=False):
            msgs = super().build_messages(question, passages, gold=gold)
            return [{"role": "system", "content": "바뀐 지시문"}, msgs[1]]

    with pytest.raises(DataValidationError, match="다른 프롬프트"):
        h.evaluator(fakes, NewPrompt()).run("dev", "base")


def test_resume_refuses_results_made_with_other_source_text(fakes, h):
    h.evaluator(fakes).run("dev", "base")

    class NewText(fakes.Data):
        def gold_passages(self, item):
            return [p.model_copy(update={"text": p.text + " (다시 추출)"}) for p in super().gold_passages(item)]

    with pytest.raises(DataValidationError, match="다른 지문"):
        h.evaluator(fakes, data=NewText()).run("dev", "base")


def test_run_stops_when_a_document_is_in_two_splits(fakes, h):
    leaked = fakes.Data([*fakes.Data().items, fakes.item("d9", "dev", "t", [1])])  # 학습 문서 t 가 개발에도
    with pytest.raises(DataValidationError, match="같은 문서"):
        h.evaluator(fakes, data=leaked).run("dev", "base")


def test_run_counts_eval_items_with_same_context_as_train(fakes, artifacts, h):
    class SameText(fakes.Data):
        def gold_passages(self, item):
            ps = super().gold_passages(item)
            return [p.model_copy(update={"text": "학습 원문"}) for p in ps] if item.qid == "f2" else ps

    h.evaluator(fakes, data=SameText()).run("final", "base")
    checks = json.loads((artifacts / "checks.json").read_text(encoding="utf-8"))
    assert checks["same_context_as_train"] == {"dev": 0, "final": 1} and checks["same_context_qids"]["final"] == ["f2"]


def test_items_without_source_text_are_not_counted_as_same_context(fakes, artifacts, h):
    class NoText(fakes.Data):
        def gold_passages(self, item):
            return [] if item.qid == "f2" else super().gold_passages(item)  # 지정 원문이 빈 평가 문항

    exception = QAItem(qid="t2", split="train", sources=[], question="범위 밖 질문", answer="답할 수 없다")
    h.evaluator(fakes, data=NoText([*fakes.Data().items, exception])).run("final", "base")
    checks = json.loads((artifacts / "checks.json").read_text(encoding="utf-8"))
    assert checks["same_context_as_train"] == {"dev": 0, "final": 0}


def test_one_retrieval_error_is_recorded_and_shared_by_all_versions(fakes, artifacts, h):
    class Flaky(fakes.Retriever):
        def retrieve(self, query, k):
            if query.endswith("f2"):
                raise RetrievalError("검색 실패")
            return super().retrieve(query, k)

    ev = h.evaluator(fakes, retriever=Flaky())
    assert ev.run("final", "base")["error"] == 1
    ev.run("final", "sft")
    for v in ("base", "sft"):
        row = next(r for r in h.rows(artifacts / f"final_{v}.jsonl") if r["qid"] == "f2")
        assert row["status"] == "error" and row["error_code"] == "retrieval_failed"


def test_stale_mock_run_with_other_items_is_left_out(fakes, artifacts, h):
    ev = h.evaluator(fakes)
    ev.run("dev", "base")
    stale = {**h.rows(artifacts / "dev_base.jsonl")[0], "qid": "m-dev-1", "version": "mock"}  # 다른 문항의 mock 결과
    (artifacts / "dev_mock.jsonl").write_text(json.dumps(stale, ensure_ascii=False) + "\n", encoding="utf-8")
    ev.make_sheet("dev")
    assert "base" in ev.compare("dev")


def test_run_records_output_tokens_and_answers_cut_at_the_limit(fakes, artifacts, h):
    h.evaluator(fakes, fakes.TokenGenerator({"d1": MAX_NEW_TOKENS, "d2": 40})).run("dev", "base")
    rows = {r["qid"]: r for r in h.rows(artifacts / "dev_base.jsonl")}
    assert (rows["d1"]["output_tokens"], rows["d1"]["hit_max_tokens"]) == (MAX_NEW_TOKENS, True)
    assert (rows["d2"]["output_tokens"], rows["d2"]["hit_max_tokens"]) == (40, False)
    assert rows["d1"]["status"] == "ok"  # 끊긴 답도 응답으로 남긴다
    assert (rows["d3"]["output_tokens"], rows["d3"]["hit_max_tokens"]) == (None, None)  # 생성기가 모르면 None


def test_run_leaves_output_tokens_unknown_when_the_generator_does_not_report_them(fakes, artifacts, h):
    h.evaluator(fakes).run("dev", "base")
    row = h.rows(artifacts / "dev_base.jsonl")[0]
    assert row["output_tokens"] is None and row["hit_max_tokens"] is None


class _NamedGenerator:
    """다른 모델명으로 답하는 생성기를 만든다 (named=True 면 생성 전에 모델명을 알려 준다)."""

    @staticmethod
    def make(fakes, name, named):
        class Gen(fakes.Generator):
            def generate(self, question, passages, version, *, gold=False, callbacks=None):
                return super().generate(question, passages, version, gold=gold).model_copy(update={"model_name": name})

        if named:
            Gen.current_model_name = lambda self, version: name
        return Gen()


def test_resume_refuses_another_model_before_running_when_the_generator_reports_its_name(fakes, artifacts, h):
    h.evaluator(fakes).run("dev", "sft")  # sft-model 로 3문항 모두 끝남
    with pytest.raises(DataValidationError, match="다른 모델"):
        h.evaluator(fakes, _NamedGenerator.make(fakes, "other-adapter", named=True)).run("dev", "sft")


def test_resume_refuses_another_model_at_the_first_new_answer(fakes, artifacts, h):
    h.evaluator(fakes).run("dev", "sft")
    path = artifacts / "dev_sft.jsonl"
    path.write_text(path.read_text(encoding="utf-8").splitlines(keepends=True)[0], encoding="utf-8")  # 1문항만 남김
    with pytest.raises(DataValidationError, match="다른 모델"):
        h.evaluator(fakes, _NamedGenerator.make(fakes, "other-adapter", named=False)).run("dev", "sft")
    assert len(h.rows(path)) == 1  # 다른 모델의 답은 쓰지 않았다


def test_rerun_after_deleting_results_records_a_new_start_time(fakes, artifacts, h):
    h.evaluator(fakes).run("dev", "base")
    meta = artifacts / "dev_base.meta.json"
    m = json.loads(meta.read_text(encoding="utf-8"))
    meta.write_text(json.dumps({**m, "started_at": "2000-01-01T00:00:00+00:00"}), encoding="utf-8")
    (artifacts / "dev_base.jsonl").unlink()
    h.evaluator(fakes).run("dev", "base")
    assert json.loads(meta.read_text(encoding="utf-8"))["started_at"] != "2000-01-01T00:00:00+00:00"


def test_empty_saved_search_results_give_a_clear_error(fakes, artifacts, h):
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "final_contexts.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(DataValidationError, match="빈 파일"):  # common.io.read_jsonl 이 원인을 알려 준다
        h.evaluator(fakes).run("final", "base")


def test_search_options_are_recorded_and_changed_options_stop_reuse(fakes, artifacts, h, monkeypatch):
    for name in ("RETRIEVAL_VECTOR", "RETRIEVAL_RERANK", "RETRIEVAL_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("RETRIEVAL_VECTOR", "True")
    h.evaluator(fakes).run("final", "base")
    meta = json.loads((artifacts / "final_base.meta.json").read_text(encoding="utf-8"))
    assert meta["search"]["options"] == {"RETRIEVAL_RERANK": "false", "RETRIEVAL_VECTOR": "true"}
    saved = h.rows(artifacts / "final_contexts.jsonl")[0]["search"]
    assert saved["options"] == meta["search"]["options"]

    monkeypatch.setenv("RETRIEVAL_RERANK", "0")  # 비움과 같은 뜻이라 같은 설정이다
    h.evaluator(fakes).run("final", "sft")

    monkeypatch.setenv("RETRIEVAL_RERANK", "true")
    with pytest.raises(DataValidationError, match="검색 설정"):
        h.evaluator(fakes).run("final", "dpo")
