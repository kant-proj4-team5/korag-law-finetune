"""train / dev 문서 분할 규칙 (convert_sources_pdfs.py 와 korag.py 가 같이 쓴다).

- 제공받은 val 은 학습·개발에 쓰지 않고 마지막 시험(final)으로만 쓴다.
- 원본 train 문서 중 골든데이터셋(train)에 문항이 있는 문서를 문서 id 해시 순으로 DEV_EVERY 개마다 1개씩 dev 로 뗀다.
- 한 문서가 train 문항의 DEV_BIG_SHARE 이상이면 dev 에 넣지 않는다 (사례집 한 문서가 dev 를 차지하는 것을 막는다).
- 같은 입력이면 항상 같은 결과다. 규칙을 바꾸면 dev 목록이 달라지므로 학습 전에만 바꾼다.
"""

from __future__ import annotations

import hashlib

DEV_EVERY = 5
DEV_BIG_SHARE = 0.2


def dev_docs(train_doc_ids: list[str]) -> set[str]:
    """train 문항의 doc_id 목록(문항마다 하나, 중복 포함)을 받아 dev 로 뗄 doc_id 집합을 돌려준다."""
    count: dict[str, int] = {}
    for d in train_doc_ids:
        count[d] = count.get(d, 0) + 1
    total = len(train_doc_ids)
    docs = sorted(count, key=lambda d: hashlib.sha1(d.encode()).hexdigest())
    return {d for i, d in enumerate(docs) if i % DEV_EVERY == 0 and count[d] < DEV_BIG_SHARE * total}
