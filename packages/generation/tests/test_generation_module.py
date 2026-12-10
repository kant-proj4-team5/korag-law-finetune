"""생성 모듈 테스트 (담당: 생성). 자유롭게 추가한다."""

import pytest

from common.constants import MAX_INPUT_TOKENS
from common.errors import ModelConfigError
from common.tokens import count_prompt_tokens
from common.types import Passage
from generation import create_generator
from generation.context import assemble
from generation.finetune import checks
from generation.prompt import build_messages


def _p(cid, text, rank=None):
    return Passage(chunk_id=cid, doc_id="d", source="a.pdf", page=1, text=text, rank=rank, score=None if rank is None else 1.0)


def test_assemble_drops_rest_after_first_overflow():
    ps = [_p("c1", "가" * 50, 1), _p("c2", "나" * 900, 2), _p("c3", "다" * 10, 3)]
    limit = count_prompt_tokens(build_messages("질문?", ps[:1]), len) + 80  # c1 은 들어가고 c2 는 안 들어가는 한도
    ctx = assemble("질문?", ps, build_messages, len, limit=limit)
    assert [p.chunk_id for p in ctx.passages] == ["c1"] and ctx.dropped == ["c2", "c3"]


def test_non_mock_version_without_config_fails_clearly(monkeypatch):
    monkeypatch.delenv("BASE_ENDPOINT_URL", raising=False)
    with pytest.raises(ModelConfigError, match="BASE_ENDPOINT_URL"):
        create_generator(len).generate("q", [_p("c1", "본문")], "base")


# ---------- 파인튜닝 검사 함수 (가짜 토크나이저로 Qwen3 템플릿 흉내) ----------

class FakeQwenTokenizer:
    """글자 하나 = 토큰 하나, 특수 토큰은 한 토큰. Qwen3 템플릿(enable_thinking=False)을 흉내 낸다."""

    SPECIAL = ["<|im_start|>", "<|im_end|>"]

    def convert_tokens_to_ids(self, t):
        return 100000 + self.SPECIAL.index(t)

    def _encode(self, s):
        out, i = [], 0
        while i < len(s):
            for sp in self.SPECIAL:
                if s.startswith(sp, i):
                    out.append(self.convert_tokens_to_ids(sp)); i += len(sp); break
            else:
                out.append(ord(s[i])); i += 1
        return out

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        s = "".join(f"<|im_start|>{m['role']}\n" + (("<think>\n\n</think>\n\n") if m["role"] == "assistant" else "")
                    + f"{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            s += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return self._encode(s) if tokenize else s


MSGS = [{"role": "system", "content": "S"}, {"role": "user", "content": "질문"}, {"role": "assistant", "content": "답변"}]


def test_encode_masks_prompt_and_keeps_answer_with_eos():
    tok = FakeQwenTokenizer()
    checks.check_template(tok, MSGS)
    e = checks.encode_example(tok, MSGS)
    target = [t for t in e["labels"] if t != -100]
    assert target == [ord("답"), ord("변"), tok.convert_tokens_to_ids("<|im_end|>")]


def test_encode_rejects_too_long_instead_of_truncating():
    long_user = [MSGS[0], {"role": "user", "content": "가" * (MAX_INPUT_TOKENS + 10)}, MSGS[2]]
    with pytest.raises(checks.CheckError, match="한도"):
        checks.encode_example(FakeQwenTokenizer(), long_user)


@pytest.mark.parametrize("cfg, ok", [
    ({"base_model_name_or_path": "unsloth/Qwen3-14B-unsloth-bnb-4bit", "r": 16,
      "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}, True),
    ({"base_model_name_or_path": "unsloth/Qwen3-14B-bnb-4bit", "r": 16, "target_modules": []}, False),
    ({"base_model_name_or_path": "unsloth/Qwen3-14B-unsloth-bnb-4bit", "r": 32,
      "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}, False),
])
def test_adapter_config_check(cfg, ok):
    if ok:
        checks.check_adapter_config(cfg)
    else:
        with pytest.raises(checks.CheckError):
            checks.check_adapter_config(cfg)


def test_restore_check_detects_mismatch():
    rec = {"input_ids": [1, 2], "input_tokens": 2, "sft": "답"}
    checks.check_restore(rec, [1, 2], "답")
    with pytest.raises(checks.CheckError):
        checks.check_restore(rec, [1, 2], "다른 답")


# ---------- (선택) DPO 안전장치 ----------

class _T:
    """torch 없이 쓰는 작은 가짜 텐서."""

    def __init__(self, v, dtype="bf16"):
        self.v, self.dtype = list(v), dtype

    def float(self):
        return _T(self.v, "fp32")

    def detach(self):
        return self

    def clone(self):
        return _T(self.v, self.dtype)

    def __sub__(self, o):
        return _T([a - b for a, b in zip(self.v, o.v)])

    def __abs__(self):
        return _T([abs(a) for a in self.v])

    def max(self):
        return max(self.v)


class _P:
    def __init__(self, v, requires_grad=True):
        self.data, self.requires_grad = _T(v), requires_grad

    def detach(self):
        return self.data

    def __sub__(self, o):
        return self.data - o


class _M:
    def __init__(self, params):
        self.params = params

    def named_parameters(self):
        return iter(self.params.items())


def test_prepare_lora_casts_to_fp32_and_rejects_non_lora():
    m = _M({"layer.lora_A.weight": _P([0.1, 0.2]), "embed.weight": _P([1.0], requires_grad=False)})
    before = checks.prepare_lora_for_dpo(m)
    assert set(before) == {"layer.lora_A.weight"} and m.params["layer.lora_A.weight"].data.dtype == "fp32"
    with pytest.raises(checks.CheckError, match="LoRA 가 아닌"):
        checks.prepare_lora_for_dpo(_M({"embed.weight": _P([1.0])}))
    with pytest.raises(checks.CheckError, match="학습할 파라미터가 없습니다"):
        checks.prepare_lora_for_dpo(_M({"layer.lora_A.weight": _P([1.0], requires_grad=False)}))


@pytest.mark.parametrize("loss, ok", [(0.6931, True), (0.69, True), (0.5, False), (float("nan"), False)])
def test_initial_dpo_loss_must_be_log2(loss, ok):
    if ok:
        checks.check_initial_dpo_loss(loss)
    else:
        with pytest.raises(checks.CheckError):
            checks.check_initial_dpo_loss(loss)


def test_lora_change_detects_no_update():
    m = _M({"x.lora_B.weight": _P([0.1, 0.2])})
    before = checks.prepare_lora_for_dpo(m)
    with pytest.raises(checks.CheckError, match="변화가 0"):
        checks.check_lora_changed(m, before)
    m.params["x.lora_B.weight"].data = _T([0.1, 0.25], "fp32")
    assert checks.check_lora_changed(m, before) == pytest.approx(0.05)
