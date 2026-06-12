# 밥심 AI - 급식판 사진으로 오늘 조식 먹었는지 확인하기

부산소프트웨어마이스터고 급식판 사진을 올리면, 사진 속 음식을 인식해서
NEIS 오늘 조식 메뉴랑 맞는지 보고 "오늘 급식 먹었네"를 판정한다.

---

## 어떻게 풀었나

문제는 학교 조식 메뉴가 거의 매일 바뀐다는 거다. NEIS 실데이터로 267일을 봤더니
고유 메뉴가 340개였고, 그중 56%가 딱 한 번만 나왔다. 이러면 "음식 N종 분류기"를
고정으로 학습시키는 접근은 안 통한다. 그래서 그날 NEIS 메뉴를 후보로 던져주고
이미지랑 텍스트를 맞추는 방식(오픈 보캐뷸러리 매칭)으로 갔다.

```
[급식판 사진]   --칸 crop-->   KoCLIP 이미지 임베딩
                                     |
                             코사인 유사도 (+ probe 보정)
                                     |
[오늘 NEIS 조식]  --한글-->    KoCLIP 텍스트 임베딩
                                     |
                  헝가리안으로 메뉴<->칸 매칭 -> coverage -> ACCEPT / REJECT
```

- 본체(학습 안 함): 한국어 CLIP `Bingsu/clip-vit-large-patch14-ko`(ViT-L/14)로 제로샷 매칭. 메뉴가 매일 바뀌어도 버틴다.
- 부스터(학습): CLIP 임베딩 위에 올린 로지스틱(linear-probe). 아는 음식이면 prior로 거들어 준다. 어휘를 143에서 220클래스로 늘렸다.
- 메뉴: NEIS OpenAPI(키 없이)로 조식을 실시간 조회하고 정제. canon 정규화로 쌀밥류, 죽류 같은 변형은 대표 클래스로 묶는다.

### 중간에 손본 것들

1. 엔진을 base(ViT-B/32)에서 large(ViT-L/14)로 올렸다. 못 알아보는 음식 제로샷 매칭이 K=6에서 0.68 -> 0.78, 학습 probe top1이 74% -> 82%.
2. 어휘를 크게 늘렸다. NEIS 조식 기록 중 못 알아보던 메뉴 279개를 분류해서 canon 자동매핑 267개랑 신규 62클래스(만둣국, 어묵국, 카레라이스, 요거트, 푸딩, 파이, 붕어빵 등)를 Openverse CC 이미지로 모았다. 143 -> 220클래스. 실제 조식 메뉴 커버리지가 16.8% -> 92.8%, 검증 가능한 날짜가 39일 -> 267일(전부)로 올라갔다.
3. 검출 게이트를 순위 기반으로 바꿨다. 클래스가 220개나 되니 probe 절대확률은 다 비슷비슷해서, 자기 칸에서 probe 순위가 5등 안이면 있다고 보는 식으로 했다. 그 결과 실제 메뉴 트레이 판정 AUC 0.999(균형정확도 0.985), 합성 급식판 AUC 1.00/0.99. 클래스가 두 배로 늘고 웹 잡음이 섞여 polled top1은 0.67로 내려갔지만, 메뉴 후보가 정해진 상황에선 검증 성능이 오히려 올라갔다.

---

## 검증 결과 (실측)

| 평가 | 지표 | base(v1) | **large+확장(v2)** |
|---|---|---|---|
| 폐쇄집합 인식 | KoCLIP zero-shot top1 / top5 | 24.2 / 50.8% | **29.1 / 59.2%** |
| 폐쇄집합 인식 | **linear-probe** top1 / top5 | 74.1 / 95.6% | **81.6 / 97.7%** |
| 폐쇄집합 인식 | CNN fine-tune top1 / top5 | 73.9 / 93.2% | 74.8 / 91.4% |
| 메뉴매칭(probe) | K=4 / K=6 | 99.0 / 98.7% | **99.2 / 98.4%** |
| 메뉴매칭(CLIP-only, 미지음식) | K=4 / K=6 | 74.8 / 67.3% | **83.0 / 76.5%** |
| 어휘 커버리지(실제 NEIS 조식) | 메뉴 항목 % | 16.8% | **92.8%** |
| 검증 가능 날짜 | 267일 중 | 39일 | **267일 (전부)** |
| 실제 메뉴 트레이 판정 | AUC / 균형정확도 | 0.876 / 0.78 | **0.999 / 0.985** |
| 합성 급식판(어휘내 클린) | AUC (easy / hard) | 0.967 / 0.936 | **1.000 / 0.991** |
| probe 클래스 수 | 개 | 143 | **220** |

지표랑 그림 전체는 `artifacts/metrics.json`(합성, 메뉴매칭), `artifacts/metrics_expanded.json`(실제 메뉴, 어휘확장),
`artifacts/figures/*.png`, `notebooks/validation.ipynb`에 있다.

---

## 빠른 시작

```bash
pip install -r requirements.txt          # scipy, timm, matplotlib, tqdm, huggingface_hub 등
                                          # (torch/transformers/sentence-transformers/datasets는 환경에 이미 있다고 가정)

python scripts/01_build_menu_vocab.py    # NEIS 조식 기록 받아서 data/menu_vocab.json 만들기 (실데이터)
python scripts/02_download_data.py       # 한식 143클래스 데이터셋 받아서 data/kfood_images/, train/val 분할
python scripts/03_train_classifier.py    # KoCLIP linear-probe + CNN 학습, artifacts/ 랑 폐쇄집합 지표
python scripts/05_make_synth_trays.py    # 합성 급식판 평가셋 만들기, data/synth_trays/
python scripts/06_evaluate.py            # 종합 검증(합성, 메뉴매칭), artifacts/metrics.json 이랑 그림
python scripts/08_expand_vocab.py        # [v2] 빈출 메뉴 CC 이미지 모아서 확장 probe (143 -> 158)
python scripts/10_mass_expand.py         # [v3] 분류 결과로 대량 확장 (220클래스, 커버리지 92.8%)
python scripts/09_evaluate_expanded.py   # 실제 NEIS 메뉴로 base vs 확장 비교, 임계 보정
python scripts/build_notebook.py         # notebooks/validation.ipynb 생성

# 데모: 실제 NEIS 날짜로 합성한 급식판 판정
python scripts/07_demo.py

# 아무 급식판 이미지로 바로 판정
python -m babsim.verify --image data/demo_tray.png --date 20241121
```

---

## 구조

```
config.py                 학교코드(C10/7150658), 조식코드, 모델ID, 임계값
babsim/
  neis.py                 NEIS 조식 fetch + 정제(알레르기/괄호 제거)
  data.py                 143클래스 다운로드, 영문->한글 매핑, train/val 분할
  recognize.py            KoCLIP 엔진(이미지/텍스트 임베딩) + LinearProbe + match_matrix
  synth_tray.py           음식 이미지를 6칸 급식판 레이아웃에 합성
  segment.py              칸 위치 잡기(고정 그리드 + 빈칸 휴리스틱)
  verify.py               전체 흐름: 이미지+메뉴 -> 헝가리안 매칭 -> 먹음여부 판정
scripts/                  01~10 파이프라인 + 노트북 생성기
notebooks/validation.ipynb  검증 리포트(실측 지표, 그림, 한계)
artifacts/                모델 가중치, 지표, 그림 (gitignore)
data/                     데이터셋, 합성 트레이 (gitignore)
```

---

## 한계랑 앞으로

1. 실제 급식판 사진이 부족하다. 공개 데이터셋 + 합성 급식판으로 학습/검증했는데, 합성판은 진짜 스테인리스 트레이의 빛 반사나 잔반, 음식 겹침, 조명 차이를 다 못 살린다. 결국 실제 사진을 모아서 마지막에 한 번 더 보정해야 한다.
2. 어휘 커버리지는 16.8%에서 92.8%까지 올렸다(220클래스, 267일 전부 검증 가능). 남은 7%쯤(niche 메뉴 17개)은 CC 이미지가 없어서 제로샷에 기댄다. 실제 급식판 사진을 모으면 학교 고유 메뉴까지 커버할 수 있다.
3. 신규 62클래스는 웹에서 긁은 CC 이미지라 잡음이 좀 섞여 있다(그래서 polled top1이 0.67). 실사 급식판으로 다시 학습하면 나아진다.
4. 비슷하게 생긴 것끼리 헷갈린다. 죽이랑 죽, 고기랑 고기, 매일 나오는 배추김치 같은 것들. 아는 메뉴가 충분히 들어오면 잘 가른다.
5. 칸 나누는 건 cv2 없는 환경이라 고정 그리드만 깔아둔 상태다. 실제 사진엔 SAM이나 학습형 검출기로 바꿀 여지가 있다.

정리하면, large 엔진에 어휘 대량 확장(143 -> 220, 커버리지 92.8%)이랑 검출 게이트 개선을 더해서
실제 NEIS 조식 메뉴를 거의 전부 검증할 수 있게 됐고(267/267일), 실제 메뉴 트레이 판정은
AUC 0.999, 균형정확도 0.985까지 나왔다. 다음 과제는 실제 급식판 사진을 모아서
깨끗한 분포로 다시 학습하고 임계를 재보정하는 거다.
