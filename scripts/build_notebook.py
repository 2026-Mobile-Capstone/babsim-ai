"""notebooks/validation.ipynb 생성기 (의존성 없이 raw JSON으로 작성)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

NB = config.ROOT / "notebooks" / "validation.ipynb"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}


cells = [
    md("""# 밥심 - 급식판 사진으로 오늘 조식 먹었는지 확인하기 (검증 노트북)

부산소프트웨어마이스터고 급식판 사진을 받아서 음식을 인식하고, NEIS 오늘 조식 메뉴랑 맞는지 본다. 한마디로 오늘 급식을 먹었는지 확인하는 거다.

설계에서 제일 고민했던 부분: 학교 조식은 메뉴가 거의 매일 바뀐다. 267일 동안 고유 메뉴가 340개나 나왔고 그중 절반 넘게가 딱 한 번만 등장했다. 그래서 고정된 N-클래스 분류기로는 답이 안 나오고, 그날 NEIS 메뉴를 후보로 줘서 이미지랑 텍스트를 맞추는 방식(KoCLIP)을 본체로 잡았다.

흐름은 이렇다. 급식판에서 칸을 잘라 KoCLIP으로 임베딩하고, 한글 메뉴도 임베딩해서, probe로 살짝 보정한 다음, 헝가리안으로 메뉴랑 칸을 1:1로 붙이고, 메뉴 중 몇 개나 찾았는지(coverage)로 판정한다.

중간에 손본 것들. 엔진을 base에서 large(ViT-L/14)로 올렸고, NEIS에 나오는데 못 알아보던 메뉴들을 분류해서 canon 자동매핑 267개랑 신규 62클래스를 모아 143클래스에서 220클래스로 늘렸다. 그 결과 실제 메뉴 커버리지가 16.8%에서 92.8%로, 검증 가능한 날짜가 39일에서 267일 전부로 올라갔다. probe 절대확률이 평탄해진 건 순위 기반 게이트로 처리했다.

> 실제 급식판 사진이 없어서 공개 한식 데이터셋이랑 합성 급식판으로 학습/검증했다. 한계는 맨 아래에 솔직하게 적어둔다."""),

    code("""import sys, json, pprint
sys.path.insert(0, '..')
import config
from pathlib import Path
from PIL import Image
from IPython.display import Image as IPyImage, display
ART, FIG, DATA = config.ARTIFACTS_DIR, config.FIGURES_DIR, config.DATA_DIR
metrics = json.loads((ART/'metrics.json').read_text(encoding='utf-8'))
print('device:', config.DEVICE, '| 보정 임계(coverage):', config.COVERAGE_THRESHOLD)"""),

    md("""## 1. NEIS 조식 메뉴 (실데이터)
키 없이 OpenAPI로 그날 조식을 받아서 알레르기 번호랑 괄호를 떼어낸다."""),
    code("""from babsim import neis
for d in ['20240304', '20241121']:
    print(d, '조식:', neis.fetch_meal(d))"""),

    md("""## 2. 143 한식 클래스 인식 (학습 결과)
세 가지를 비교한다.
- KoCLIP 제로샷: 학습 없이 클래스명이랑 매칭만. 사실상 메인.
- KoCLIP linear-probe: 임베딩 위에 올린 로지스틱. 데이터 적을 때 거들어 준다.
- CNN 미세조정: efficientnet_b0. 비교용 baseline."""),
    code("""pprint.pprint(metrics['closed_set_143way'])
display(IPyImage(filename=str(FIG/'closedset_bar.png')))"""),

    md("""## 3. 오픈 보캐뷸러리 메뉴 매칭 (실제 과제랑 같은 모양)
held-out 이미지마다 [정답 + 실제 NEIS 메뉴 몇 개]를 후보로 주고 1등 맞히는 비율을 본다. 후보 수 K를 바꿔가며.
배포했을 때 실제로 하는 일(그날 메뉴 6개쯤 중에 어느 칸이 뭔지)을 그대로 재보는 셈이다."""),
    code("""pprint.pprint(metrics['open_vocab_menu_matching'])
display(IPyImage(filename=str(FIG/'menu_matching.png')))"""),

    md("""## 4. 합성 급식판으로 '먹었나' 판정 (전체 흐름)
- positive: 메뉴 = 트레이 음식(그날 급식). ACCEPT 기대.
- negative: 메뉴 = 다른 날 음식. REJECT 기대.
- hard-neg: 절반만 겹침. REJECT 기대.
coverage(메뉴 찾은 비율)를 기준으로 ROC 그리고 임계 보정. probe 없이 CLIP만 쓴 보수적인 하한도 같이 본다."""),
    code("""pprint.pprint(metrics['synthetic_tray_verification'])
display(IPyImage(filename=str(FIG/'tray_roc.png')))
display(IPyImage(filename=str(FIG/'tray_score_hist.png')))"""),

    md("""## 5. 라이브 데모 (실제 NEIS 날짜로 합성한 급식판)
`data/demo_tray.png`(20241121 조식 중 모델이 아는 음식으로 만든 트레이)을 실제 사진 경로(고정 그리드 + 빈칸 제거)로 검증해 본다."""),
    code("""from babsim import recognize, verify
engine = recognize.CLIPEngine()
probe = verify._load_probe()   # 확장한 probe 우선
img = Image.open(DATA/'demo_tray.png').convert('RGB')
display(img.resize((450, 300)))
menu = neis.fetch_meal('20241121')
res = verify.verify(img, menu, engine, probe)   # boxes=None 이면 실제사진 경로로 탄다
print(res.explain())"""),
    code("""# 일부러 틀린 메뉴를 넣어보면 REJECT가 나와야 한다
res_neg = verify.verify(img, ['비빔밥','잡채','불고기','만두'], engine, probe)
print(res_neg.explain())"""),

    md("""## 6. 어휘 확장 효과 (실제 NEIS 메뉴 트레이)
NEIS에서 못 알아보던 메뉴 279개를 분류해서 canon 자동매핑 267개랑 신규 62클래스를 모았다(143에서 220클래스로).
조식 날짜마다 합성 트레이를 만들어서 기본 probe(143)랑 대량 확장 probe를 비교한다."""),
    code("""mass = json.loads((ART/'mass_expand_report.json').read_text(encoding='utf-8'))
mexp = json.loads((ART/'metrics_expanded.json').read_text(encoding='utf-8'))
print('총 클래스:', mass['n_classes'], '(신규 +%d)' % mass['new_added'])
print('NEIS 메뉴 커버리지(등장기준):', f"16.8% -> {mass['coverage_appearances']:.1%}")
print('검증가능 날짜:', mexp['buildable_days'])
print('실제 메뉴 트레이 판정:'); pprint.pprint(mexp['real_menu_tray_eval'])
display(IPyImage(filename=str(FIG/'expand_compare.png')))"""),

    md("""## 7. 실제 급식판 사진 검증 (직접 찍은 거)
실제 부산소마고 급식판 사진(`data/real/IMG_4695.jpg`)에 220클래스 모델을 돌려본 결과.
칸을 제대로 자른 기준으로 음식별 인식이랑 최종 '먹었나' 판정까지."""),
    code("""import numpy as np
from babsim import recognize, verify, canon
rmenu = ['기장밥','유부된장국','돈육메추리알장조림','열무액젓무침','투움바떡볶이','배추김치','카프리썬']
rboxes = json.loads((DATA/'real'/'boxes.json').read_text(encoding='utf-8'))
reng = recognize.CLIPEngine(); rprobe = verify._load_probe()
rimg = Image.open(DATA/'real'/'IMG_4695.jpg').convert('RGB')
display(IPyImage(filename=str(DATA/'real'/'result_annotated.jpg')))
boxes = [tuple(rboxes[n]) for n in rboxes]
rres = verify.verify(rimg, rmenu, reng, rprobe, boxes=boxes)
print(rres.explain())"""),

    md("""## 8. 한계랑 앞으로
1. 실제 급식판 사진이 부족하다. 검증은 거의 합성 트레이라 빛 반사나 잔반, 음식 겹침은 안 들어가 있다. 진짜 사진은 위 7번에서 처음 한 장 돌려봤다.
2. 어휘 커버리지는 많이 올렸다(16.8% -> 92.8%, 220클래스). 남은 7%쯤(niche 메뉴 17개)은 CC 이미지가 없어서 제로샷에 기댄다.
3. 신규 62클래스는 웹에서 긁은 거라 잡음이 좀 있다. 그래서 polled top1은 0.67로 떨어졌는데, rank<5 게이트랑 메뉴 후보 제약 덕에 검증 AUC는 0.999가 나온다.
4. 투움바떡볶이(크림소스)처럼 학습 분포랑 많이 다른 변형은 놓친다. 실사로 다시 학습하면 나아질 거다.
5. 칸 나누는 건 아직 cv2 없이 고정 그리드만 깔아둔 상태. 실제 트레이엔 SAM이나 학습형 검출기로 바꿀 여지가 있다.

정리하면, large 엔진에 어휘 대량 확장(143->220, 커버리지 92.8%, 267일 전부 검증 가능)이랑 순위 게이트를 더해서 실제 메뉴 트레이 판정 AUC 0.999, 균형정확도 0.985, 합성 급식판 AUC 1.00/0.99까지 나왔다."""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
NB.parent.mkdir(parents=True, exist_ok=True)
NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("작성:", NB)
