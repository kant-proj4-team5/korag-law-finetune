"""수업 공통 조건 (튜터 안내). 바꾸려면 학습 전에 튜터와 배포 가능 여부를 확인한다."""

# 기본 모델: 튜터 Endpoint 가 이 모델·리비전에 팀 LoRA 어댑터를 얹어 서빙한다
BASE_MODEL_ID = "unsloth/Qwen3-14B-unsloth-bnb-4bit"
BASE_MODEL_REVISION = "46105e245750aad3be7fd1d81c21cb03a0e438ed"
BASE_MODEL_NAME = "qwen3-14b-base"  # Endpoint 호출용 공통 기본 모델명

# 팀 토큰 한도: 입력 + 출력 합계 3,072토큰, 출력 512 → 입력(채팅 템플릿·지시문·질문·지문) 최대 2,560
# 튜터가 Endpoint 최대 길이를 4,096 으로 열어 두었고, 그 안에서 팀이 3,072 로 정했다 (2026-12-03, 2,048 · 256 에서 올림).
# 테스트 결과에 따라 바뀔 수 있다. 값은 여기서만 바꾸고, 바꾸기 전 한도로 낸 학습·평가 결과와 섞어 비교하지 않는다.
MAX_TOTAL_TOKENS = 3072
MAX_NEW_TOKENS = 512
MAX_INPUT_TOKENS = MAX_TOTAL_TOKENS - MAX_NEW_TOKENS

LORA_MAX_R = 16  # r>16 은 튜터 확인 필요
LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# 데이터셋
KORAG_REPO = "LDCC/korag"

# 발제문 8장 팀 공통 기준
MIN_CRITERIA = 2  # 판정 기준 수
MIN_PREFERENCE_PAIRS = 3  # 선호쌍 수
MIN_FINAL_JUDGED = 20  # 최종 평가에서 직접 대조할 서로 다른 문항 수

# 팀 저장소 (Hugging Face 조직 aicampusLLM 의 teamNN)
HF_ORG = "aicampusLLM"
