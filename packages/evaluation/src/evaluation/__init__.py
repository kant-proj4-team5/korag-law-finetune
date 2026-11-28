"""평가 모듈 진입점. app/ 만 이 함수를 부른다."""

from common.interfaces import DataProvider, Evaluator, Generator, Retriever

from .criteria import CRITERIA
from .evaluator import SimpleEvaluator


def create_evaluator(data: DataProvider, retriever: Retriever, generator: Generator, top_k: int) -> Evaluator:
    return SimpleEvaluator(data, retriever, generator, top_k)


__all__ = ["CRITERIA", "SimpleEvaluator", "create_evaluator"]
