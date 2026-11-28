"""생성 모듈 진입점. app/ 만 이 함수를 부른다. 파인튜닝(Colab)은 generation/finetune/ 에 있다."""

from common.interfaces import Generator as GeneratorProtocol
from common.tokens import TokenCounter

from .generator import Generator


def create_generator(token_counter: TokenCounter) -> GeneratorProtocol:
    return Generator(token_counter)


__all__ = ["Generator", "create_generator"]
