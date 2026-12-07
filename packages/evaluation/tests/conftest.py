"""평가 모듈 테스트용 가짜 데이터 · 검색기 · 생성기 (common 계약만 따른다)."""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import pytest

from common.errors import ModelTimeoutError
from common.io import artifacts_dir
from common.types import GenerationResult, Page, Passage, QAItem
from evaluation import CRITERIA, SimpleEvaluator

# 학습 문서 1개(t), 개발 문서 1개(d, 3문항), 최종 문서 1개(f, 6문항). 같은 문서는 한 묶음에만
PAGES = {
    ("t", 1): "학습 원문",
    ("d", 1): "개발 원문 1쪽",
    ("d", 2): "개발 원문 2쪽",
    ("f", 1): "최종 원문 1쪽",
    ("f", 2): "최종 원문 2쪽",
}


def _item(qid: str, split: str, doc: str, pages: list[int]) -> QAItem:
    return QAItem(
        qid=qid,
        split=split,
        sources=[{"doc_id": doc, "doc": f"{doc}.pdf", "pages": pages}],
        question=f"질문 {qid}",
        answer=f"답 {qid}",
    )


ITEMS = (
    [_item("t1", "train", "t", [1])]
    + [_item(f"d{i}", "dev", "d", [1]) for i in range(1, 4)]
    + [_item(f"f{i}", "final", "f", [1, 2] if i == 1 else [1]) for i in range(1, 7)]
)


class FakeData:
    def __init__(self, items: list[QAItem] | None = None) -> None:
        self.items = items or ITEMS

    def prepare(self) -> dict:
        return {}

    def load_corpus(self) -> list[Page]:
        return [Page(doc_id=d, source=f"{d}.pdf", page=p, text=t) for (d, p), t in PAGES.items()]

    def load_items(self, split):
        return [i for i in self.items if i.split == split]

    def load_eval_items(self, stage):
        return self.load_items(stage)

    def gold_passages(self, item):
        return [
            Passage(
                chunk_id=f"{s['doc_id']}-{p}-gold",
                doc_id=s["doc_id"],
                source=s["doc"],
                page=p,
                text=PAGES[(s["doc_id"], p)],
            )
            for s in item.sources
            for p in s["pages"]
        ]

    def load_preference_pairs(self):
        return []


def passage(doc: str, page: int, rank: int) -> Passage:
    return Passage(
        chunk_id=f"{doc}-{page}",
        doc_id=doc,
        source=f"{doc}.pdf",
        page=page,
        text=PAGES[(doc, page)],
        score=1.0 / rank,
        rank=rank,
    )


class FakeRetriever:
    """질문별로 정해 둔 지문을 돌려준다. 기본은 최종 문서 1 · 2쪽."""

    def __init__(self, results: dict[str, list[Passage]] | None = None) -> None:
        self.results = results or {}
        self.calls = 0

    def retrieve(self, query, k):
        self.calls += 1
        qid = query.removeprefix("질문 ")
        return self.results.get(qid, [passage("f", 1, 1), passage("f", 2, 2)])[:k]

    def as_langchain(self, k):
        raise NotImplementedError


class FakeGenerator:
    """버전 이름이 들어간 답을 돌려준다. fail 에 (버전, qid) 를 넣으면 시간 초과, use_first 면 첫 지문만 넣는다."""

    def __init__(self, fail: set[tuple[str, str]] | None = None, use_first: bool = False) -> None:
        self.fail = fail or set()
        self.use_first = use_first
        self.calls = 0
        self.golds: list[bool] = []  # build_messages · generate 가 받은 gold 인자 (프롬프트 A/B)

    def build_messages(self, question, passages, *, gold=False):
        self.golds.append(gold)
        return [
            {"role": "system", "content": "지시문"},
            {"role": "user", "content": "\n".join(p.text for p in passages) + f"\n질문: {question}"},
        ]

    def generate(self, question, passages, version, *, gold=False, callbacks=None):
        self.calls += 1
        qid = question.removeprefix("질문 ")
        if (version, qid) in self.fail:
            raise ModelTimeoutError("timeout")
        used = passages[:1] if self.use_first else passages
        return GenerationResult(
            answer=f"{version} 답 {qid}",
            model_version=version,
            model_name=f"{version}-model",
            used_passages=used,
            dropped_passages=[p.chunk_id for p in passages[len(used) :]],
            messages=self.build_messages(question, used, gold=gold),
            input_tokens=10,
            latency_ms=1.0,
        )

    def warmup(self, version):
        pass


class TokenGenerator(FakeGenerator):
    """답의 토큰 수를 알려 주는 생성기 (Colab 노트북 생성기 흉내). tokens 에 없는 문항은 None."""

    def __init__(self, tokens: dict[str, int], **options) -> None:
        super().__init__(**options)
        self.tokens = tokens
        self.last: int | None = None

    def generate(self, question, passages, version, *, gold=False, callbacks=None):
        self.last = None
        result = super().generate(question, passages, version, gold=gold, callbacks=callbacks)
        self.last = self.tokens.get(question.removeprefix("질문 "))
        return result

    def last_output_tokens(self):
        return self.last


@pytest.fixture(autouse=True)
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("ARTIFACTS_DIR", str(tmp_path))
    return tmp_path / "eval"


@pytest.fixture
def fakes():
    """테스트에서 가짜 객체를 만들 때 쓴다 (importlib 모드라 conftest 를 직접 import 할 수 없다)."""
    return SimpleNamespace(
        Data=FakeData,
        Retriever=FakeRetriever,
        Generator=FakeGenerator,
        TokenGenerator=TokenGenerator,
        passage=passage,
        item=_item,
    )


# ---------- 테스트 도우미 (h 픽스처) ----------

C = next(iter(CRITERIA))  # 판정 기준 이름은 바뀌므로 첫 번째 기준을 쓴다


def _evaluator(fakes, generator=None, data=None, retriever=None, **options):
    return SimpleEvaluator(
        data or fakes.Data(), retriever or fakes.Retriever(), generator or fakes.Generator(), 2, **options
    )


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames), list(reader)


def _edit_csv(path, fn):
    header, rows = _read_csv(path)
    for row in rows:
        fn(row)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        w.writerows(rows)


def _key(artifacts, stage):
    _, rows = _read_csv(artifacts / f"judge_{stage}_key.csv")
    key = {}
    for r in rows:
        key.setdefault(r["qid"], {})[r["label"]] = r["version"]
    return key


def _fill_applies(stage, value="Y"):
    """해당 기준 시트를 채운다. value 는 'Y' · 'N' 이거나 qid → 'Y'/'N' 함수 (모든 기준에 같은 값)."""
    pick = value if callable(value) else (lambda q: value)
    _edit_csv(
        artifacts_dir("eval", f"judge_{stage}_applies.csv"),
        lambda row: row.update({k: pick(row["qid"]) for k in row if k.startswith("applies_")}),
    )


def _sheets(ev, stage, applies="Y"):
    """eval-sheet 두 번: 해당 기준 시트를 만들고 채운 뒤 판정자 시트를 만든다."""
    ev.make_sheet(stage)
    _fill_applies(stage, applies)
    ev.make_sheet(stage)


def _judge(artifacts, stage, verdict, *, sheets=("j1", "j2")):
    """verdict(version, qid) → 'Y' | 'N' | '' 로 시트를 채운다 (해당 기준이 N 인 칸은 비워 둔다)."""
    key = _key(artifacts, stage)

    def fill(row):
        for lab, v in key[row["qid"]].items():
            if row[f"{lab}_status"] != "ok":
                continue
            for c in CRITERIA:  # 기준이 여러 개여도 같은 값으로 채운다 (집계 검사는 C 로 한다)
                if row[f"applies_{c}"] != "N":
                    row[f"{lab}_{c}"] = verdict(v, row["qid"])

    for s in sheets:
        _edit_csv(artifacts / f"judge_{stage}_{s}.csv", fill)


def _dev_runs(fakes, *, overlap=0, fail=None):
    """dev 를 base · sft 로 실행하고 판정자 시트까지 만든 평가기 (해당 기준은 모두 Y)."""
    ev = _evaluator(fakes, fakes.Generator(fail=fail), overlap_count=overlap)
    ev.run("dev", "base")
    ev.run("dev", "sft")
    _sheets(ev, "dev")
    return ev


@pytest.fixture
def h():
    """테스트 도우미: 평가기 만들기, 결과 · CSV 읽기 · 고치기, 대응표 읽기, 해당 기준 · 판정 채우기, 시트 두 단계."""
    return SimpleNamespace(
        C=C,
        evaluator=_evaluator,
        rows=_rows,
        read_csv=_read_csv,
        edit_csv=_edit_csv,
        key=_key,
        judge=_judge,
        dev_runs=_dev_runs,
        fill_applies=_fill_applies,
        sheets=_sheets,
    )
