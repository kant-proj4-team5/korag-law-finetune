"""입력 조건: A(base · 지정 원문 PDF 쪽) · B-1(base · 청크) · B-2(sft · 청크) 세 실행을 함께 판정 · 비교한다."""

import json

import pytest

from common.errors import DataValidationError
from common.types import Passage
from evaluation.run.checks import gold_pages_in


class _OldPromptGenerator:
    """기존 프롬프트로 만드는 생성기 (A). 지시문만 다르다."""

    def __init__(self, base, model_name=None):
        self._base = base
        self._model_name = model_name

    def build_messages(self, question, passages, *, gold=False):
        messages = self._base.build_messages(question, passages, gold=gold)
        return [{**messages[0], "content": "기존 지시문"}, *messages[1:]]

    def generate(self, question, passages, version, *, gold=False, callbacks=None):
        g = self._base.generate(question, passages, version, gold=gold, callbacks=callbacks)
        return g.model_copy(
            update={
                "messages": self.build_messages(question, g.used_passages, gold=gold),
                "model_name": self._model_name or g.model_name,
            }
        )

    def warmup(self, version):
        pass


def _chunk_data(fakes):
    """지정 원문 대신 청크를 주는 데이터 (B). chunk_id 와 본문이 PDF 쪽과 다르다."""

    class ChunkData(fakes.Data):
        def gold_passages(self, item):
            return [
                Passage(
                    chunk_id=f"{p.doc_id}-c{p.page}",
                    doc_id=p.doc_id,
                    source=p.source,
                    page=p.page,
                    text=f"청크 {p.text}",
                )
                for p in super().gold_passages(item)
            ]

    return ChunkData()


def _three_runs(fakes, h, *, a_model=None):
    """A · B-1 · B-2 를 dev 로 실행한 평가기 (시트 · 비교표는 B 평가기로 만든다)."""
    a = h.evaluator(fakes, _OldPromptGenerator(fakes.Generator(), a_model), overlap_count=0)
    a.run("dev", "base", condition="pdf")
    b = h.evaluator(fakes, data=_chunk_data(fakes), overlap_count=0)
    b.run("dev", "base")
    b.run("dev", "sft")
    return b


def test_condition_run_has_its_own_result_files(fakes, artifacts, h):
    h.evaluator(fakes).run("dev", "base", condition="pdf")
    assert {r["version"] for r in h.rows(artifacts / "dev_base_pdf.jsonl")} == {"base"}
    meta = json.loads((artifacts / "dev_base_pdf.meta.json").read_text(encoding="utf-8"))
    assert meta["run"] == "base_pdf" and meta["version"] == "base" and meta["condition"] == "pdf"
    assert not (artifacts / "dev_base.jsonl").exists()


def test_unknown_condition_is_refused(fakes, h):
    with pytest.raises(ValueError, match="condition must be one of"):
        h.evaluator(fakes).run("dev", "base", condition="chunks")


def test_report_has_finetune_context_and_reference_comparisons(fakes, artifacts, h):
    ev = _three_runs(fakes, h)
    h.sheets(ev, "dev")
    table = {"base_pdf": "N", "base": "Y", "sft": "Y"}
    h.judge(artifacts, "dev", lambda v, q: table[v])
    report = ev.compare("dev")
    assert "- pdf 원문 = A: base · 지정 원문 PDF 쪽 + 기존 프롬프트" in report
    assert "| 파인튜닝: base VS sft | 모델 | 0 / 3 | 같음 |" in report
    assert "| 컨텍스트 엔지니어링: pdf 원문 VS base | 입력 조건 | 3 / 3 | 다름 |" in report
    assert "| 참고: pdf 원문 VS sft | 모델 + 입력 조건 | 3 / 3 | 다름 |" in report
    # 4칸 집계는 비교 셋을 열로 둔 표 하나
    assert "|  | 파인튜닝 (B-1 VS B-2) | 컨텍스트 엔지니어링 (A VS B-1) | 참고 (A VS B-2) |" in report
    assert "| 개선 | 0 | 3 | 3 |" in report  # A 는 미충족, B 는 충족
    assert "| 분모 (4칸 합) | 3 | 3 | 3 |" in report
    _, rows = h.read_csv(artifacts / "judge_dev.csv")
    assert {r[f"base_pdf_{h.C}"] for r in rows} == {"N"} and {r[f"sft_{h.C}"] for r in rows} == {"Y"}


def test_report_starts_with_conclusions_for_a_vs_b1_and_b1_vs_b2(fakes, artifacts, h):
    ev = _three_runs(fakes, h)
    waiting = ev.compare("dev")
    assert waiting.index("## 결론") < waiting.index("## 실행 기록")
    assert "- A (pdf 원문): 기본 모델 · 지정 원문 PDF 쪽 + 기존 프롬프트" in waiting
    assert "### 최종 선정\n\n직접 판정이 끝나지 않아 아직 없다:" in waiting

    h.sheets(ev, "dev")
    table = {"base_pdf": "N", "base": "Y", "sft": "Y"}
    h.judge(artifacts, "dev", lambda v, q: table[v])
    report = ev.compare("dev")
    conclusion = report[report.index("## 결론") : report.index("## 실행 기록")]
    assert "- B-2 (sft): 학습 모델 (LoRA SFT) · 기본 입력 (청크 + 서비스 프롬프트)" in conclusion
    # A 는 B-1 보다 못하고(점수 −3), B-2 는 B-1 과 같아(0) 바꾸기 전인 B-1 을 둔다
    assert "### 최종 선정: B-1 (base)" in conclusion
    # 최종 선정 제목 바로 아래에 실행 설명
    assert conclusion.index("### 최종 선정") < conclusion.index("- A (pdf 원문):") < conclusion.index("| 비교 |")
    assert "| A VS B-1 | 3 | 0 | 0 / 0 | 3 | B-1 (base) |" in conclusion
    assert "| B-1 VS B-2 | 0 | 0 | 0 / 0 | 0 | B-1 (base) |" in conclusion
    # 실행별 결과는 실행을 열로 둔 표 하나
    assert "| 기준 | A (pdf 원문) | B-1 (base) | B-2 (sft) |" in conclusion
    assert f"| {h.C} | 0 / 3 (0.0%) | 3 / 3 (100.0%) | 3 / 3 (100.0%) |" in conclusion
    assert "| 응답 성공 (평가 문항 전체) | 3 / 3 (100.0%) | 3 / 3 (100.0%) | 3 / 3 (100.0%) |" in conclusion
    a_b1, b1_b2 = conclusion.split("### A VS B-1 실험 결과")[1].split("### B-1 VS B-2 실험 결과")
    assert "- 4칸 (분모 3): 둘 다 충족 0 · 개선 3 · 악화 0 · 둘 다 미충족 0" in a_b1
    assert "- 개선이 악화보다 3건 많다." in a_b1
    assert "- 4칸 (분모 3): 둘 다 충족 3 · 개선 0 · 악화 0 · 둘 다 미충족 0" in b1_b2
    assert "- 개선과 악화가 같다." in b1_b2
    assert "참고" not in conclusion  # 두 효과가 섞인 비교는 결론에 쓰지 않는다
    html = (artifacts / "report_dev.html").read_text(encoding="utf-8")
    assert '>결론</h2>' in html and "공유하지 않는다" not in html


def test_final_pick_uses_direct_comparison_when_a_and_b2_both_beat_b1(fakes, artifacts, h):
    ev = _three_runs(fakes, h)
    h.sheets(ev, "dev")
    table = {"base_pdf": "Y", "base": "N", "sft": "Y"}
    h.judge(artifacts, "dev", lambda v, q: table[v])
    report = ev.compare("dev")
    conclusion = report[report.index("## 결론") : report.index("## 실행 기록")]
    # A · B-2 가 둘 다 B-1 보다 나아 A VS B-2 로 가른다. 같으면(0) 바꾸기 전인 A 를 둔다
    assert "| A VS B-1 | 0 | 3 | 0 / 0 | -3 | A (pdf 원문) |" in conclusion
    assert "| B-1 VS B-2 | 3 | 0 | 0 / 0 | 3 | B-2 (sft) |" in conclusion
    assert "| A VS B-2 | 0 | 0 | 0 / 0 | 0 | A (pdf 원문) |" in conclusion
    assert "### 최종 선정: A (pdf 원문)" in conclusion
    assert "모델과 입력이 함께 바뀐 비교로 둘을 가렸다" in conclusion


def test_sheet_shows_the_input_each_answer_received(fakes, artifacts, h):
    ev = _three_runs(fakes, h)
    h.sheets(ev, "dev")
    header, rows = h.read_csv(artifacts / "judge_dev_j1.csv")
    assert "input_context" not in header and {"A_input", "B_input", "C_input"} <= set(header)
    key = h.key(artifacts, "dev")
    for r in rows:
        for lab, run in key[r["qid"]].items():
            assert r[f"{lab}_input"].startswith("청크 ") == (run != "base_pdf")


def test_sheet_keeps_one_input_column_when_inputs_are_the_same(fakes, artifacts, h):
    h.dev_runs(fakes)
    header, _ = h.read_csv(artifacts / "judge_dev_j1.csv")
    assert "input_context" in header and "A_input" not in header


def test_context_comparison_refuses_another_model(fakes, h):
    ev = _three_runs(fakes, h, a_model="other-model")
    with pytest.raises(DataValidationError, match="입력 조건만 바꾼 비교인데 모델이 다릅니다"):
        ev.make_sheet("dev")


def test_finetune_comparison_still_needs_the_same_inputs(fakes, h):
    h.evaluator(fakes).run("dev", "base")  # B-1 을 PDF 쪽으로 돌림
    ev = h.evaluator(fakes, data=_chunk_data(fakes))
    ev.run("dev", "sft")
    with pytest.raises(DataValidationError, match="다른 지문"):
        ev.make_sheet("dev")


def test_gold_pages_count_every_page_the_passage_spans(fakes):
    item = fakes.item("d9", "dev", "d", [1, 2])
    start_only = Passage(chunk_id="c", doc_id="d", source="d.pdf", page=1, text="본문")
    spanning = Passage(chunk_id="c", doc_id="d", source="d.pdf", page=1, pages=[1, 2], text="본문")
    assert gold_pages_in(item, [start_only]) == [("d", 1)]  # pages 가 없으면 시작 쪽만 본다
    assert gold_pages_in(item, [spanning]) == [("d", 1), ("d", 2)]
