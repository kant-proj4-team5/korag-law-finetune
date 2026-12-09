"""입력 지문 RAGAS: 같은 입력 점수 다시 쓰기, 비교표의 보조 표."""

import asyncio
import json
import shutil

import pytest

from evaluation.files import ragas_run_path
from evaluation.report.ragas_inputs import import_prompts, score_inputs


class FakeJudge:
    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), []

    def key(self):
        return {"model": "fake"}

    async def ascore(self, question, reference, contexts):
        qid = question.removeprefix("질문 ")
        self.calls.append(qid)
        assert contexts == ("개발 원문 1쪽",)  # 머리줄 · 질문 줄을 뺀 지문 본문만 보낸다
        if qid in self.fail:
            raise TimeoutError("심판 시간 초과")
        return {"context_recall": 1.0, "context_precision": 0.5}


def _labeled_generator(fakes, **options):
    """지문을 생성 모듈과 같은 `[S1] (문서 쪽)` 표기로 넣는 생성기."""

    class Labeled(fakes.Generator):
        def build_messages(self, question, passages, *, gold=False):
            del gold  # 지시문만 바뀌므로 이 테스트와 상관없다
            body = "\n\n".join(f"[S{i}] ({p.source} {p.page}쪽)\n{p.text}" for i, p in enumerate(passages, start=1))
            return [
                {"role": "system", "content": "지시문"},
                {"role": "user", "content": f"본문:\n{body}\n\n질문: {question}"},
            ]

    return Labeled(**options)


def test_scores_reuse_the_same_input_and_appear_in_the_report(fakes, artifacts, h):
    ev = h.evaluator(fakes, _labeled_generator(fakes, fail={("sft", "d3")}), overlap_count=0)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    assert "점수 파일이 없다 (확인 안 됨)" in ev.compare("dev")

    judge = FakeJudge(fail={"d2"})
    summary = asyncio.run(score_inputs("dev", judge))
    # base 는 셋 다 보내고, sft 는 d1 을 base 점수로 다시 쓴다. 실패한 d2 는 점수가 없어 다시 보내고, 호출 실패한 d3 은 매기지 않는다
    assert sorted(judge.calls) == ["d1", "d2", "d2", "d3"]
    assert (summary["sft"].sent, summary["sft"].reused, summary["sft"].failed) == (1, 1, 1)
    report = ev.compare("dev")
    assert "| base | 3 | 1.00 (n=2) | 0.50 (n=2) | 1 | 0 | 0 |" in report  # 실패는 0점이 아니라 따로 집계한다
    assert "| sft | 2 | 1.00 (n=1) | 0.50 (n=1) | 1 | 0 | 0 |" in report
    assert 'fake 설정: `{"model": "fake"}`' in report and "### 입력 지문 RAGAS (fake 보조 지표)" in report

    judge.fail.clear()
    judge.calls.clear()
    asyncio.run(score_inputs("dev", judge))
    assert judge.calls == ["d2"]  # 매긴 입력은 다시 부르지 않고, sft 의 d2 는 base 점수를 쓴다
    assert "| sft | 2 | 1.00 (n=2) | 0.50 (n=2) | 0 | 0 | 0 |" in ev.compare("dev")


def test_other_run_folder_reuses_imported_scores(fakes, artifacts, h, tmp_path, monkeypatch):
    ev = h.evaluator(fakes, _labeled_generator(fakes), overlap_count=0)
    ev.run("dev", "base")
    asyncio.run(score_inputs("dev", FakeJudge(fail={"d2"})))  # 실패 줄은 가져가지 않는다
    other = tmp_path / "e2"
    (other / "eval").mkdir(parents=True)
    for p in artifacts.glob("dev_base.*"):
        if not p.name.endswith(".ragas.jsonl"):
            shutil.copy2(p, other / "eval" / p.name)
    with ragas_run_path("dev", "base").open("a", encoding="utf-8") as f:  # 다른 심판이 매긴 줄은 가져가지 않는다
        f.write(json.dumps({"qid": "d2", "input_sha256": "x", "judge": {"model": "other"}, "scores": {}}) + "\n")
    (artifacts / "search").mkdir()
    (artifacts / "search" / "ragas_prompts.json").write_text('{"language": "korean"}', encoding="utf-8")
    monkeypatch.setenv("ARTIFACTS_DIR", str(other))
    # 번역한 프롬프트를 가져온다 (폴더마다 다시 번역하면 심판 키가 달라져 점수를 다시 쓰지 못한다)
    assert import_prompts([artifacts]) == artifacts / "search" / "ragas_prompts.json"
    assert (other / "eval" / "search" / "ragas_prompts.json").read_text(encoding="utf-8") == '{"language": "korean"}'
    assert import_prompts([artifacts]) is None  # 이미 있으면 그대로 둔다

    judge = FakeJudge()
    summary = asyncio.run(score_inputs("dev", judge, shared=[artifacts, other / "eval"]))
    assert judge.calls == ["d2"]  # 가져온 점수의 입력은 다시 매기지 않는다
    assert summary["base"].imported == 2  # 같은 심판의 성공 줄만 (실패 줄 · 다른 심판 줄 · 자기 폴더는 건너뛴다)
    rows = [json.loads(line) for line in ragas_run_path("dev", "base").read_text(encoding="utf-8").splitlines()]
    assert {json.dumps(r["judge"]) for r in rows} == {json.dumps(FakeJudge().key())}
    summary = asyncio.run(score_inputs("dev", FakeJudge(), shared=[artifacts]))
    assert summary["base"].imported == 0  # 이미 있는 줄은 다시 붙이지 않는다


def test_report_does_not_use_scores_of_a_changed_input(fakes, artifacts, h):
    ev = h.evaluator(fakes, _labeled_generator(fakes), overlap_count=0)
    ev.run("dev", "base")
    asyncio.run(score_inputs("dev", FakeJudge()))
    path = ragas_run_path("dev", "base")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["input_sha256"] = "다른 입력"  # 실행을 다시 돌려 입력이 바뀐 것과 같다
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert "| base | 3 | 1.00 (n=2) | 0.50 (n=2) | 0 | 1 | 0 |" in ev.compare("dev")


def test_score_inputs_skips_inputs_without_passage_heads_and_rejects_unknown_runs(fakes, artifacts, h):
    ev = h.evaluator(fakes, overlap_count=0)  # 기본 가짜 생성기는 지문 머리줄 없이 넣는다
    ev.run("dev", "base")
    judge = FakeJudge()
    summary = asyncio.run(score_inputs("dev", judge))
    assert judge.calls == [] and summary["base"].unreadable == 3
    with pytest.raises(ValueError, match="실행 결과가 없는 실행"):
        asyncio.run(score_inputs("dev", judge, ["sft"]))
