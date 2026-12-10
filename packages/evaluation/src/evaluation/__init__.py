"""평가 모듈 진입점. app/ 만 이 함수를 부른다."""

from common.interfaces import DataProvider, Evaluator, Generator, Retriever
from evaluation.criteria import CRITERIA
from evaluation.evaluator import SimpleEvaluator


def create_evaluator(data: DataProvider, retriever: Retriever, generator: Generator, top_k: int) -> Evaluator:
    """서비스 기본 구성의 평가기 (계약: common.interfaces.Evaluator)."""
    return SimpleEvaluator(data, retriever, generator, top_k)


__all__ = ["CRITERIA", "SimpleEvaluator", "create_evaluator"]
