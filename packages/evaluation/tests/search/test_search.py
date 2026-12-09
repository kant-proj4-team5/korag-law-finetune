"""검색 비교: 검색 결과 저장 · 코드 지표 · RAGAS 점수 이어 쓰기 · 비교표."""

import asyncio
import json

import pytest

from common.errors import DataValidationError
from common.types import GoldChunk, Passage, QAItem
from evaluation.files import ragas_path, search_report_path
from evaluation.search.metrics import passage_chunk_ids, reference_chunk_ids, score_item
from evaluation.search.ragas_judge import MAX_TOKENS, JudgeConfig, RagasJudge
from evaluation.search.report import compare_search
from evaluation.search.runs import run_search


def _chunk(page, *, evidence=True):
    text = f"최종 원문 {page}쪽"
    return GoldChunk(
        doc_id="f",
        doc="f.pdf",
        pages=[page],
        chunk_id=f"f-{page}",
        chunk_text=text,
        evidence=[{"article": "제1조", "text": text}] if evidence else [],
    )


def _final(qid, chunks):
    return QAItem(
        qid=qid,
        split="final",
        question=f"질문 {qid}",
        answer=f"답 {qid}",
        sources=[{"doc_id": "f", "doc": "f.pdf", "pages": [1, 2]}],
        gold_chunks=chunks,
    )


def _items(fakes):
    train_dev = [i for i in fakes.Data().items if i.split != "final"]
    finals = [
        _final("f1", [_chunk(2), _chunk(1, evidence=False)]),  # 근거 청크 f-2, f-1 은 오답 청크
        _final("f2", [_chunk(3)]),  # 근거 청크가 검색되지 않는다
        _final("f3", []),  # 근거 청크 없음 → recall · MRR 분모에서 빠진다
    ]
    return [*train_dev, *finals]


def _passage(page, rank):
    return Passage(chunk_id=f"f-{page}", doc_id="f", source="f.pdf", page=page, text=f"최종 원문 {page}쪽", rank=rank)


def test_reference_chunks_skip_distractor_chunks():
    item = _final("q", [_chunk(2), _chunk(1, evidence=False)])
    assert reference_chunk_ids(item) == ("f-2",)


def test_merged_passage_ids_are_split_into_pieces():
    assert passage_chunk_ids("f#0002+0003") == {"f#0002", "f#0003"}
    assert passage_chunk_ids("f-2+f-3") == {"f-2", "f-3"}  # 순번이 없는 조각은 청크 id 를 그대로 잇는다
    assert passage_chunk_ids("f#0002") == {"f#0002"}


def test_score_item_counts_pieces_of_merged_passage():
    item = _final("q", [_chunk(2), _chunk(3)])
    merged = _passage(1, 1).model_copy(update={"chunk_id": "f-1+f-3"})
    score = score_item(item, [merged, _passage(2, 2)])
    assert (score.recall, score.reciprocal_rank) == (1.0, 1.0)


def test_score_item_counts_recall_and_first_rank():
    item = _final("q", [_chunk(2), _chunk(3)])
    score = score_item(item, [_passage(1, 1), _passage(2, 2)])
    assert (score.recall, score.reciprocal_rank, score.page_coverage) == (0.5, 0.5, "전부")
    assert score_item(item, [], failed=True).recall is None  # 검색 실패는 0 이 아니다
    assert score_item(_final("q", []), [_passage(1, 1)]).recall is None  # 근거 청크 없음


def test_run_search_saves_once_per_name(fakes):
    data, retriever = fakes.Data(_items(fakes)), fakes.Retriever()
    first = run_search(data, retriever, 2, "bm25")
    again = run_search(data, retriever, 2, "bm25")
    assert first["items"] == 3 and not first["resumed"] and again["resumed"] and retriever.calls == 3


def test_run_search_stops_when_same_name_has_other_settings(fakes):
    data = fakes.Data(_items(fakes))
    run_search(data, fakes.Retriever(), 2, "bm25")
    with pytest.raises(DataValidationError, match="검색 설정"):
        run_search(data, fakes.Retriever(), 1, "bm25")  # top_k 가 다르다


def test_compare_search_reports_code_metrics_per_setting(fakes):
    data = fakes.Data(_items(fakes))
    run_search(data, fakes.Retriever(), 2, "bm25")
    run_search(data, fakes.Retriever({"f1": [_passage(2, 1), _passage(1, 2)]}), 2, "rerank")
    report = compare_search(data)
    # 근거 청크 있는 문항 2개: f1 은 recall 1 · 2위(bm25) 또는 1위(rerank), f2 는 recall 0 · MRR 0
    assert "| `bm25` | 3 | 0 | 2 | 0.500 | 0.250 | 3 | 0 | 0 | 0 |" in report
    assert "| `rerank` | 3 | 0 | 2 | 0.500 | 0.500 | 3 | 0 | 0 | 0 |" in report
    assert search_report_path().read_text(encoding="utf-8") == report


class FakeJudge:
    def __init__(self, fail=()):
        self.fail, self.calls = set(fail), []

    def key(self):
        return {"model": "fake"}

    async def ascore(self, question, reference, contexts):
        qid = question.removeprefix("질문 ")
        self.calls.append(qid)
        if qid in self.fail:
            raise TimeoutError("심판 시간 초과")
        return {"context_recall": 1.0, "context_precision": 0.5}


def test_compare_search_ragas_records_failures_and_resumes(fakes):
    data = fakes.Data(_items(fakes))
    run_search(data, fakes.Retriever(), 2, "bm25")
    judge = FakeJudge(fail={"f2"})
    report = compare_search(data, judge=judge)
    assert sorted(judge.calls) == ["f1", "f2"]  # 근거 청크 없는 f3 은 보내지 않는다
    assert "| 1.000 (n=1) | 0.500 (n=1) | 1 |" in report  # 실패는 0점이 아니라 따로 집계한다
    rows = [json.loads(line) for line in ragas_path("bm25").read_text(encoding="utf-8").splitlines()]
    assert {r["qid"]: "error" in r for r in rows} == {"f1": False, "f2": True}

    judge.fail.clear()
    judge.calls.clear()
    report = compare_search(data, judge=judge)
    assert judge.calls == ["f2"] and "| 1.000 (n=2) | 0.500 (n=2) | 0 |" in report  # 매긴 문항은 다시 부르지 않는다


def test_ragas_judge_scores_with_structured_llm(tmp_path):
    pytest.importorskip("ragas")  # 선택 설치 [ragas] 가 없으면 이 테스트만 건너뛴다
    from ragas.llms.base import InstructorBaseRagasLLM  # noqa: PLC0415  # [ragas] extras, 없으면 위에서 건너뛴다

    class FakeLLM(InstructorBaseRagasLLM):
        def generate(self, prompt, response_model):
            raise NotImplementedError

        async def agenerate(self, prompt, response_model):
            if "classifications" in response_model.model_fields:  # 문맥 재현율: 참고 답 문장 둘 중 하나만 지문에 있다
                return response_model(
                    classifications=[
                        {"statement": "가", "reason": "있음", "attributed": 1},
                        {"statement": "나", "reason": "없음", "attributed": 0},
                    ]
                )
            return response_model(reason="쓸모 있음", verdict=1)  # 문맥 정밀도: 지문마다 한 번

    judge = RagasJudge(FakeLLM(), JudgeConfig(model="fake", api_key="x"), prompts_path=tmp_path / "prompts.json")
    scores = asyncio.run(judge.ascore("질문", "참고 답", ["지문 1", "지문 2"]))
    assert scores == {"context_recall": 0.5, "context_precision": pytest.approx(1.0)}
    assert judge.key()["model"] == "fake" and judge.key() == judge.key()


@pytest.mark.parametrize(("model", "arg"), [("gpt-5.6-luna", "max_completion_tokens"), ("gpt-4o-mini", "max_tokens")])
def test_ragas_judge_raises_the_output_limit_for_reasoning_models(model, arg):
    pytest.importorskip("ragas")  # 선택 설치 [ragas] 가 없으면 이 테스트만 건너뛴다
    judge = RagasJudge.from_config(JudgeConfig(model=model, api_key="x"))
    # ragas 기본 한도 1024 로는 추론 모델의 프롬프트 번역 · 판정 JSON 이 잘린다
    assert judge._llm._map_provider_params()[arg] == MAX_TOKENS
