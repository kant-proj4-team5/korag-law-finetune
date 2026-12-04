"""목업 DataProvider: 가상 고정 데이터를 돌려준다. 계약(common.interfaces.DataProvider)을 그대로 지킨다."""

from __future__ import annotations

from common.checks import validate_preference_pairs, validate_split
from common.errors import DataValidationError
from common.types import Page, Passage, PreferencePair, QAItem, Split, Stage

from . import fixture


class MockDataProvider:
    def __init__(self) -> None:
        self._pages = [Page(doc_id=d, source=s, page=p, text=t, **fixture.DOCS[d]) for d, s, p, t in fixture.PAGES]
        self._items = [QAItem(qid=q, split=sp, sources=src, question=qu, answer=a, gold_chunks=fixture.GOLD_CHUNKS.get(q, []))
                       for q, sp, src, qu, a in fixture.ITEMS]
        validate_split({s: self.load_items(s) for s in ("train", "dev", "final")})

    def prepare(self) -> dict:
        return {"mode": "mock", "pages": len(self._pages), "items": {s: len(self.load_items(s)) for s in ("train", "dev", "final")}}

    def load_corpus(self) -> list[Page]:
        return list(self._pages)

    def load_items(self, split: Split) -> list[QAItem]:
        return [i for i in self._items if i.split == split]

    def load_eval_items(self, stage: Stage) -> list[QAItem]:
        return self.load_items(stage)  # 목업은 dev·final 전체가 평가 문항

    def gold_passages(self, item: QAItem) -> list[Passage]:
        pages = {(p.doc_id, p.page): p for p in self._pages}
        out = []
        for sc in item.sources:  # 근거 문서·쪽을 sources 순서대로
            for pg in sc["pages"]:
                p = pages.get((sc["doc_id"], pg))
                if p is None:
                    raise DataValidationError(f"qid={item.qid}: {sc['doc']} {pg}쪽이 코퍼스에 없습니다")
                out.append(Passage(chunk_id=f"{sc['doc_id']}-p{pg}-full", doc_id=sc["doc_id"], source=sc["doc"], page=pg, text=p.text))
        return out

    def load_preference_pairs(self) -> list[PreferencePair]:
        pairs = [PreferencePair(**p) for p in fixture.PREFERENCE_PAIRS]
        validate_preference_pairs(pairs, self.load_items("train"), self._pages)
        return pairs
