"""프로젝트 공통 설정 모음. 학교/끼니 코드, 모델 ID, 경로, 임계값."""
import json
from pathlib import Path

import torch

# 경로
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
for _d in (DATA_DIR, ARTIFACTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# NEIS 급식 OpenAPI
NEIS_BASE = "https://open.neis.go.kr/hub/mealServiceDietInfo"
ATPT_OFCDC_SC_CODE = "C10"        # 부산광역시교육청
SD_SCHUL_CODE = "7150658"         # 부산소프트웨어마이스터고
SCHOOL_NAME = "부산소프트웨어마이스터고등학교"
MEAL_BREAKFAST = "1"              # 조식. 우리는 조식만 쓴다
MEAL_LUNCH = "2"
MEAL_DINNER = "3"

# 모델
# 주력은 한국어 CLIP. 이미지랑 한글 메뉴명을 같은 공간에 넣고 매칭한다.
# base에서 large로 바꿨더니 처음 보는 음식 매칭이 K=6 기준 0.68 -> 0.78,
# probe top1도 74 -> 82% 올라서 large로 고정.
KOCLIP_MODEL = "Bingsu/clip-vit-large-patch14-ko"
KOCLIP_MODEL_BASE = "Bingsu/clip-vit-base-patch32-ko"  # 빠른 게 필요하면 이걸로
# 혹시 KoCLIP 로드가 안 되면 쓰는 폴백 (환경에 이미 깔려 있음)
MCLIP_IMAGE = "sentence-transformers/clip-ViT-B-32"
MCLIP_TEXT = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
# 학습용 한식 데이터셋 (143클래스, 무인증 공개)
KFOOD_DATASET = "Jiho0o0/kfood_image_englabel"

# 디바이스. 맥북이라 MPS 우선.
if torch.backends.mps.is_available():
    DEVICE = "mps"
elif torch.cuda.is_available():
    DEVICE = "cuda"
else:
    DEVICE = "cpu"

# 판정 임계값
# 결정에 쓰는 값은 coverage (오늘 메뉴 중 트레이에서 찾아낸 비율).
# 대략 positive가 0.95, negative가 0.53 근처에 몰린다.
# 06_evaluate가 ROC로 보정한 값이 파일로 있으면 그걸 가져다 쓴다.
COVERAGE_THRESHOLD = 0.80   # 보정 전 기본값
_cal = ARTIFACTS_DIR / "calibrated_threshold.json"
if _cal.exists():
    try:
        COVERAGE_THRESHOLD = float(json.loads(_cal.read_text())["DECISION_THRESHOLD"])
    except Exception:
        pass

# 합성 급식판
SEED = 42
TRAY_SIZE = (900, 600)      # 가로, 세로 px
