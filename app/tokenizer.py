"""수업 기본 모델 토크나이저 내려받기. common 은 외부 라이브러리를 쓰지 않으므로 조립 쪽(app)에 둔다."""

from __future__ import annotations

from functools import lru_cache

from common.constants import BASE_MODEL_ID, BASE_MODEL_REVISION
from common.tokens import TokenCounter


@lru_cache(maxsize=2)
def get_token_counter(repo: str | None = None, revision: str | None = None) -> TokenCounter:
    """수업 기본 모델 토크나이저. 받지 못하면 에러 (글자 수로 몰래 대체하지 않는다)."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = hf_hub_download(repo or BASE_MODEL_ID, "tokenizer.json", revision=revision or BASE_MODEL_REVISION)
    tok = Tokenizer.from_file(path)
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)
