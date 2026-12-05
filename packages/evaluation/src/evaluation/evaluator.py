"""평가 (담당: 평가). 계약: common.interfaces.Evaluator — run · make_sheet · compare.

- run         → run/runner.py   Runner.run      실행 (1단계)
- make_sheet  → judge/sheet.py  make_sheets     판정 시트 (2단계)
- compare     → report/report.py build_report   집계 · 비교표 (3단계)

TODO(evaluation): 판정 기준 2개 이상 (criteria.py, STEP 1), 원인 대조(틀린 최종 문항 지정 원문 재실행), 시연 버전 선택 근거
"""

from __future__ import annotations

from common.interfaces import DataProvider, Generator, Retriever
from common.types import Stage
from evaluation.judge.sheet import make_sheets
from evaluation.report.report import build_report
from evaluation.run.runner import Runner
from evaluation.settings import FINAL_JUDGED_COUNT, OVERLAP_COUNT


class SimpleEvaluator:
    """평가 실행 · 판정 시트 · 비교표.

    예)
        ev = SimpleEvaluator(data, retriever, generator, top_k=4)
        ev.run("dev", "base", condition="pdf")  # A
        ev.run("dev", "base")                   # B-1
        ev.run("dev", "sft")                    # B-2
        ev.make_sheet("dev")
        print(ev.compare("dev"))
    """

    def __init__(
        self,
        data: DataProvider,
        retriever: Retriever | None,
        generator: Generator | None,
        top_k: int,
        *,
        overlap_count: int = OVERLAP_COUNT,
        final_judged_count: int = FINAL_JUDGED_COUNT,
    ) -> None:
        self._runner = Runner(data, retriever, generator, top_k) if generator is not None else None
        self._overlap_count = overlap_count
        self._final_judged_count = final_judged_count

    def run(self, stage: Stage, version: str, *, condition: str | None = None) -> dict[str, object]:
        """고정 평가 문항 전체를 실행해 저장하고 요약(건수)을 돌려준다. condition 은 입력 조건 (settings.CONDITIONS).

        Raises:
          RuntimeError: 생성기 없이 만든 평가기일 때.
        """
        if self._runner is None:
            raise RuntimeError("생성기 없이 만든 평가기는 실행할 수 없습니다 (시트 · 비교표 전용)")
        return self._runner.run(stage, version, condition=condition)

    def make_sheet(self, stage: Stage) -> None:
        """판정자별 시트와 대응표를 만든다. 판정 계획을 처음 만들 때 겹쳐 판정 · 직접 판정 문항 수를 쓴다."""
        make_sheets(stage, overlap_count=self._overlap_count, final_judged_count=self._final_judged_count)

    def compare(self, stage: Stage) -> str:
        """비교표(markdown)를 만들어 돌려준다."""
        return build_report(stage)
