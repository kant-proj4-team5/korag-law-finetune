"""파인튜닝 노트북에서 쓰는 검사 함수 (교안 2·3장, 튜터 노트북·제출 안내 기준).

학습 설정(문항 수, 학습률 등)은 팀이 정하고, 이 함수들은 '조용히 망가지는 것'만 막는다.
torch·transformers 는 Colab 에만 있으므로 함수 안에서 import 한다.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from common.constants import BASE_MODEL_ID, LORA_MAX_R, LORA_TARGET_MODULES, MAX_NEW_TOKENS, MAX_TOTAL_TOKENS
from common.tokens import render_qwen3_prompt

IM_END = "<|im_end|>"
TEMPLATE_KWARGS = {"enable_thinking": False}
GENERATION = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False, "temperature": None, "top_p": None, "top_k": None}
REQUIRED_FILES = {"adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "chat_template.jinja"}


class CheckError(ValueError):
    pass


def _ids(tokenizer, messages, add_generation_prompt: bool) -> list[int]:
    out = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=add_generation_prompt, **TEMPLATE_KWARGS)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def prompt_ids(tokenizer, messages: list[dict]) -> list[int]:
    """추론 입력 [system, user] + 생성 프롬프트."""
    return _ids(tokenizer, messages[:2], add_generation_prompt=True)


def check_template(tokenizer, messages: list[dict]) -> None:
    """서비스·평가의 길이 계산(common.tokens)이 이 토크나이저의 채팅 템플릿과 같은지."""
    rendered = tokenizer.apply_chat_template(messages[:2], tokenize=False, add_generation_prompt=True, **TEMPLATE_KWARGS)
    if rendered != render_qwen3_prompt(messages[:2]):
        raise CheckError("채팅 템플릿이 common.tokens.render_qwen3_prompt 와 다릅니다 (토크나이저·리비전 확인)")


def encode_example(tokenizer, messages: list[dict]) -> dict:
    """[system, user, assistant] → input_ids, labels. 답변(+<|im_end|>)에만 손실. 길이를 자르지 않고 넘으면 에러."""
    if [m["role"] for m in messages] != ["system", "user", "assistant"]:
        raise CheckError(f"역할 순서가 system,user,assistant 가 아닙니다: {[m['role'] for m in messages]}")
    eos = tokenizer.convert_tokens_to_ids(IM_END)
    p_ids = prompt_ids(tokenizer, messages)
    full = _ids(tokenizer, messages, add_generation_prompt=False)
    if full[: len(p_ids)] != p_ids:
        raise CheckError("학습 입력의 앞부분이 추론 프롬프트와 다릅니다 (chat template / enable_thinking 확인)")
    answer = full[len(p_ids):]
    if answer.count(eos) != 1:
        raise CheckError(f"답변 부분의 {IM_END} 개수가 {answer.count(eos)}개입니다 (1개여야 함)")
    target = answer[: answer.index(eos) + 1]
    if len(p_ids) + MAX_NEW_TOKENS > MAX_TOTAL_TOKENS:
        raise CheckError(f"입력 {len(p_ids)} + 출력 {MAX_NEW_TOKENS} > {MAX_TOTAL_TOKENS} (Endpoint 한도)")
    if not 1 < len(target) <= MAX_NEW_TOKENS:
        raise CheckError(f"답변 토큰 {len(target)}개 (1 < n ≤ {MAX_NEW_TOKENS})")
    ids = p_ids + target
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(p_ids) + target}


def nonfinite_loss_callback():
    """손실이 NaN/inf 가 되면 바로 멈추는 TrainerCallback."""
    from transformers import TrainerCallback

    class StopOnNonFinite(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            loss = (logs or {}).get("loss")
            if loss is not None and not math.isfinite(loss):
                raise CheckError(f"step {state.global_step} 손실이 {loss} 입니다. 이 실행은 완료로 기록하지 않습니다")

    return StopOnNonFinite()


def check_trained(trainer) -> None:
    s = trainer.state
    if s.global_step == 0 or s.global_step != s.max_steps:
        raise CheckError(f"학습이 끝까지 가지 않았습니다: step {s.global_step}/{s.max_steps}")


def check_submission_dir(folder: Path) -> set[str]:
    files = {p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file()}
    if missing := REQUIRED_FILES - files:
        raise CheckError(f"수업용 제출 파일이 없습니다: {sorted(missing)}")
    check_adapter_config(json.loads((Path(folder) / "adapter_config.json").read_text(encoding="utf-8")))
    return files


def check_adapter_config(cfg: dict) -> None:
    """튜터 Endpoint 가 불러올 수 있는 어댑터인지 (수업 기본 모델, r ≤ 16, 대상 층)."""
    problems = []
    if str(cfg.get("base_model_name_or_path", "")).lower() != BASE_MODEL_ID.lower():
        problems.append(f"base_model_name_or_path={cfg.get('base_model_name_or_path')!r}")
    if not isinstance(cfg.get("r"), int) or cfg["r"] > LORA_MAX_R:
        problems.append(f"r={cfg.get('r')!r} (≤ {LORA_MAX_R}, 넘기려면 튜터 확인)")
    if set(cfg.get("target_modules") or []) != set(LORA_TARGET_MODULES):
        problems.append(f"target_modules={cfg.get('target_modules')}")
    if problems:
        raise CheckError("adapter_config.json 이 수업 설정과 다릅니다: " + "; ".join(problems))


def generate_once(model, tokenizer, ids: list[int]) -> str:
    """튜터 노트북과 같은 생성 설정으로 한 번 답한다. MAX_NEW_TOKENS 안에 끝나지 않으면 에러."""
    import torch

    if len(ids) + MAX_NEW_TOKENS > MAX_TOTAL_TOKENS:
        raise CheckError(f"입력 {len(ids)} + 출력 {MAX_NEW_TOKENS} > {MAX_TOTAL_TOKENS}")
    model.eval()
    x = torch.tensor([ids], device=model.device)
    with torch.inference_mode():
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), **GENERATION,
                             eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
    new = out[0, x.shape[-1]:]
    if len(new) >= MAX_NEW_TOKENS and new[-1].item() != tokenizer.eos_token_id:
        raise CheckError(f"답변이 {MAX_NEW_TOKENS}토큰 안에 끝나지 않았습니다")
    return tokenizer.decode(new, skip_special_tokens=True).strip()


# ---------- (선택) DPO 안전장치: 학습 방법은 정하지 않고 '조용히 망가지는 것'만 막는다 ----------


def prepare_lora_for_dpo(model) -> dict:
    """학습 대상이 LoRA 가중치뿐인지 확인하고 float32 로 바꾼 뒤, 학습 전 값을 돌려준다 (check_lora_changed 용).

    튜터 실험: QLoRA 에서 LoRA 가중치가 bf16 이면 작은 업데이트가 반올림으로 사라질 수 있다.
    """
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not trainable:
        raise CheckError("학습할 파라미터가 없습니다 (PeftModel.from_pretrained(..., is_trainable=True) 확인)")
    if bad := [n for n in trainable if "lora_" not in n]:
        raise CheckError(f"LoRA 가 아닌 파라미터가 학습 대상입니다: {bad[:3]}")
    for p in trainable.values():
        p.data = p.data.float()
    return {n: p.detach().clone() for n, p in trainable.items()}


def check_initial_dpo_loss(loss: float, tol: float = 1e-2) -> None:
    """첫 DPO 손실은 log(2) ≈ 0.693 이어야 한다 (학습 전에는 정책 = 기준). 아니면 기준 log-prob·마스크가 잘못된 것."""
    if not math.isfinite(loss) or abs(loss - math.log(2)) > tol:
        raise CheckError(f"첫 DPO 손실 {loss:.4f} 가 log(2)={math.log(2):.4f} 와 다릅니다. 기준 모델·라벨 마스크를 확인하세요")


def check_lora_changed(model, before: dict) -> float:
    """학습 후 LoRA 가중치가 실제로 바뀌었는지. 바뀌지 않았으면 에러, 바뀌었으면 최대 변화량을 돌려준다."""
    after = {n: p for n, p in model.named_parameters() if n in before}
    if set(after) != set(before):
        raise CheckError("학습 전후 LoRA 파라미터 목록이 다릅니다")
    delta = max(float(abs(after[n].detach() - before[n]).max()) for n in before)
    if not math.isfinite(delta) or delta == 0.0:
        raise CheckError(f"DPO 후 LoRA 가중치 변화가 {delta} 입니다 (학습률·스텝·자료형 확인)")
    return delta


def check_restore(record: dict, restored_ids: list[int], restored_answer: str) -> None:
    """새 Colab 복원 확인: 입력 토큰과 답변이 학습 직후 기록과 같아야 한다 (튜터 제출 안내)."""
    if restored_ids != record["input_ids"]:
        raise CheckError(f"입력이 다릅니다 (기록 {record['input_tokens']} / 복원 {len(restored_ids)}토큰). 토크나이저·템플릿 확인")
    if restored_answer != record["sft"]:
        raise CheckError("답변이 다릅니다. 제출 SHA, 생성 설정, 패키지 버전을 확인하세요")
