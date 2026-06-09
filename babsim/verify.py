"""급식판 사진이랑 그날 메뉴를 받아서 '오늘 급식 먹었나'를 판정하는 전체 흐름.

순서대로 보면, 사진에서 칸을 잘라내고 -> 각 칸이랑 메뉴를 CLIP으로 임베딩해서
코사인(+probe)을 구하고 -> 헝가리안으로 메뉴랑 칸을 1:1로 붙인 다음 ->
메뉴 중 몇 개나 트레이에서 찾았는지(coverage)로 ACCEPT/REJECT를 정한다.
confidence도 그냥 coverage를 쓴다.

점수는 cosine에 probe 로그확률을 살짝 더한 걸 쓰는데, 06 평가에서 이게 제일 잘 갈랐다.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import recognize, segment  # noqa: E402

# 음식이 '있다'고 볼지 정하는 기준.
# 클래스가 200개 넘으니 probe 확률 자체는 다 0.02 근처라 의미가 없는데, 순위는 잘 갈린다.
# (정답 음식은 자기 칸에서 보통 1~2등, 엉뚱한 건 15등 밖)
PROBE_TOPK = 5          # 학습한 메뉴: 제일 그 음식 같은 칸에서 probe 순위가 5등 안이면 있다고 본다
MIN_SIM_OOV = 0.24      # 학습 안 한 메뉴: 코사인이 이 값 넘어야 있다고 본다(제로샷)


@dataclass
class VerifyResult:
    decision: bool                 # 오늘 급식을 먹었는가(ACCEPT)
    confidence: float              # coverage 그대로, 0~1
    coverage: float                # 전체 메뉴 중 찾아낸 비율
    coverage_in_vocab: float       # 모델이 아는 메뉴만 놓고 본 비율 (이게 더 공정한 잣대)
    mean_cosine: float
    menu: list[str]
    matches: list[dict] = field(default_factory=list)  # {dish, comp_idx, cosine, present, in_vocab}
    n_compartments: int = 0

    def explain(self) -> str:
        n_present = sum(m["present"] for m in self.matches)
        n_invocab = sum(m["in_vocab"] for m in self.matches)
        head = "✅ 오늘 급식을 먹었습니다" if self.decision else "❌ 오늘 급식과 일치하지 않습니다"
        if n_invocab < 2:
            head += "  (검증 가능한 메뉴가 2개 미만이라 단정은 어려움)"
        lines = [
            f"판정: {head}",
            f"신뢰도(coverage): {self.coverage:.2f}  ({n_present}/{len(self.menu)} 메뉴 검출)",
            f"   아는 메뉴 기준 coverage: {self.coverage_in_vocab:.2f} "
            f"({n_invocab}개 기준) | 평균 cosine {self.mean_cosine:.3f} | 칸 {self.n_compartments}개",
            "메뉴별 매칭:",
        ]
        for m in self.matches:
            mark = "O" if m["present"] else ("-" if not m["in_vocab"] else "X")
            comp = f"칸{m['comp_idx']}" if m["comp_idx"] is not None else "미검출"
            tag = "" if m["in_vocab"] else "  [학습 안 한 메뉴, 제로샷]"
            lines.append(f"  {mark} {m['dish']:14s} -> {comp}  (cos={m['cosine']:.3f}){tag}")
        return "\n".join(lines)


def verify(
    image: Image.Image,
    menu: list[str],
    engine: recognize.CLIPEngine,
    probe: recognize.LinearProbe | None = None,
    boxes=None,
    coverage_threshold: float | None = None,
) -> VerifyResult:
    coverage_threshold = config.COVERAGE_THRESHOLD if coverage_threshold is None else coverage_threshold
    menu = [m for m in menu if m.strip()]

    drop_empty = boxes is None  # 실제 사진이면 빈칸 빼고, 합성판은 박스가 주어지니 그대로 둔다
    boxes, crops = segment.localize(image, boxes=boxes, drop_empty=drop_empty)
    if not crops or not menu:
        return VerifyResult(False, 0.0, 0.0, 0.0, 0.0, menu, [], len(crops))

    img_emb = engine.encode_images(crops)
    txt_emb = engine.encode_texts(menu)
    clip_sim = recognize.cosine_matrix(img_emb, txt_emb)              # (칸, 메뉴)
    probe_proba = probe.predict_proba(img_emb) if probe is not None else None
    match = recognize.match_matrix(clip_sim, menu, probe, probe_proba)

    # 메뉴랑 칸을 1:1로 붙인다. 모르는 메뉴를 어느 칸에 뒀는지 보여줄 때 쓴다.
    row_ind, col_ind = linear_sum_assignment(-match)
    assign = {int(c): int(r) for r, c in zip(row_ind, col_ind)}        # 메뉴 idx -> 칸 idx
    crop_top_menu = clip_sim.argmax(axis=1)                            # 각 칸이 제일 닮은 메뉴

    from babsim.canon import canon

    matches, cosines = [], []
    for m_idx, name in enumerate(menu):
        cname = canon(name)
        in_vocab = probe is not None and cname in probe.index
        if in_vocab:
            # 아는 메뉴: 그 음식 같은 칸에서 probe 순위가 top-K면 있다고 본다.
            # 헝가리안 할당이랑 따로 노는데, 이게 더 잘 버틴다.
            cls_idx = probe.index[cname]
            comp = int(probe_proba[:, cls_idx].argmax())
            rank = int(np.sum(probe_proba[comp] > probe_proba[comp, cls_idx]))
            present = bool(rank < PROBE_TOPK)
            cos = float(clip_sim[comp, m_idx])
        else:
            # 모르는 메뉴: 배정된 칸이 이 메뉴를 제일 좋아하고 코사인도 넉넉해야 인정(제로샷)
            comp = assign.get(m_idx)
            cos = float(clip_sim[comp, m_idx]) if comp is not None else 0.0
            present = bool(comp is not None and crop_top_menu[comp] == m_idx and cos >= MIN_SIM_OOV)
        cosines.append(cos)
        matches.append({"dish": name, "comp_idx": comp, "cosine": cos,
                        "present": present, "in_vocab": in_vocab})

    coverage = float(np.mean([m["present"] for m in matches])) if matches else 0.0
    inv = [m for m in matches if m["in_vocab"]]
    coverage_in_vocab = float(np.mean([m["present"] for m in inv])) if inv else coverage
    mean_cos = float(np.mean(cosines)) if cosines else 0.0

    # 모르는 메뉴는 눈으로 확인할 방법이 없으니 분모에서 빼고 본다.
    # 아는 메뉴가 2개 이상이고 그중 찾은 비율이 임계 넘으면 ACCEPT.
    # 아는 메뉴가 1개뿐이면 그것만으로 단정하긴 위험해서 일단 REJECT (이유는 explain에 적어준다).
    if probe is None:
        # probe 없이 제로샷만 쓸 땐 아는/모르는 구분이 없으니 전체 coverage로 본다
        decision = coverage >= coverage_threshold
        confidence = coverage
    else:
        decision = (len(inv) >= 2) and (coverage_in_vocab >= coverage_threshold)
        confidence = coverage_in_vocab if inv else coverage

    return VerifyResult(
        decision=decision, confidence=confidence, coverage=coverage,
        coverage_in_vocab=coverage_in_vocab, mean_cosine=mean_cos,
        menu=menu, matches=matches, n_compartments=len(crops),
    )


def _load_probe():
    # 어휘 확장한 probe가 있으면 그걸 먼저 쓰고, 없으면 기본 걸로
    for fn in ("linear_probe_expanded.joblib", "linear_probe.joblib"):
        p = config.ARTIFACTS_DIR / fn
        if p.exists():
            return recognize.LinearProbe.load(p)
    return None


def main():
    ap = argparse.ArgumentParser(description="급식판 사진 ↔ 오늘 조식 메뉴 검증")
    ap.add_argument("--image", required=True, help="급식판 이미지 경로")
    ap.add_argument("--date", help="YYYYMMDD (NEIS 조식 메뉴 자동 조회)")
    ap.add_argument("--menu", nargs="*", help="메뉴 직접 지정(공백 구분). --date 대신 사용")
    ap.add_argument("--no-probe", action="store_true")
    args = ap.parse_args()

    if args.menu:
        menu = args.menu
    elif args.date:
        from babsim import neis
        menu = neis.fetch_meal(args.date) or []
        print(f"[NEIS] {args.date} 조식: {menu}")
    else:
        ap.error("--date 또는 --menu 중 하나는 필요합니다")

    engine = recognize.CLIPEngine()
    probe = None if args.no_probe else _load_probe()
    image = Image.open(args.image).convert("RGB")
    res = verify(image, menu, engine, probe=probe)
    print(res.explain())


if __name__ == "__main__":
    main()
