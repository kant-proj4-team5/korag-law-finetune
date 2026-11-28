"""데이터 모듈 진입점. app/ 만 이 함수를 부른다 (다른 모듈은 data 를 import 하지 않는다)."""

from common.interfaces import DataProvider

from .korag import KoRAGDataProvider
from .mock.provider import MockDataProvider


def create_data_provider() -> DataProvider:
    # TODO(data): 실제 구현이 완성되면 KoRAGDataProvider() 를 돌려준다
    return MockDataProvider()


__all__ = ["KoRAGDataProvider", "MockDataProvider", "create_data_provider"]
