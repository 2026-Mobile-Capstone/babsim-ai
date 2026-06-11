"""어휘 확장이 진짜 효과 있었나 확인. 기본 probe랑 확장 probe를 실제 NEIS 조식 메뉴 트레이로 붙여본다.

조식 날짜마다 canon 매핑 돌려서 만들 수 있는 음식들로 합성 트레이를 깐다.
정답은 그날 메뉴, 오답은 겹치는 게 제일 적은 다른 날 메뉴로 잡고,
두 probe의 coverage 분포랑 AUC, 판정률을 비교해서 확장 효과를 숫자로 본다.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import canon, data, recognize, synth_tray, verify  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
try:
    plt.rcParams["font.family"] = "AppleGothic"; plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

RNG = random.Random(config.SEED)


def build_class_images():
    """확장 인덱스 val에서 클래스마다 대표 이미지(PIL)를 모아 맵으로 만든다."""
    from PIL import Image
    idx = json.loads((config.DATA_DIR / "kfood_index_expanded.json").read_text(encoding="utf-8"))
    m = {}
    for rec in idx["val"]:
        m.setdefault(rec["label_ko"], []).append(config.ROOT / rec["path"])
    return {k: [Image.open(p).convert("RGB") for p in v] for k, v in m.items()}


def buildable(menu, class_imgs):
    """메뉴 중에 canon 돌렸을 때 이미지가 있는 것만 골라 (대표이미지, 원본메뉴명)으로. 같은 canon은 한 번만."""
    out, seen = [], set()
    for d in menu:
        c = canon.canon(d)
        if c in class_imgs and c not in seen:
            seen.add(c)
            out.append((RNG.choice(class_imgs[c]), d))
    return out


def eval_probe(probe, trays, label, thr=None):
    """thr=None이면 실제 메뉴 분포로 최적 임계(Youden J) 자동 보정."""
    from sklearn.metrics import roc_auc_score, roc_curve

    pos, neg = [], []
    for img, boxes, menu, neg_menu in trays:
        rp = verify.verify(img, menu, recognize._ENGINE, probe, boxes=boxes)
        rn = verify.verify(img, neg_menu, recognize._ENGINE, probe, boxes=boxes)
        pos.append(rp.coverage_in_vocab); neg.append(rn.coverage_in_vocab)
    pos, neg = np.array(pos), np.array(neg)
    y = np.r_[np.ones_like(pos), np.zeros_like(neg)]; s = np.r_[pos, neg]
    auc = float(roc_auc_score(y, s))
    if thr is None:
        fpr, tpr, t = roc_curve(y, s)
        thr = float(t[int(np.argmax(tpr - fpr))])
    bal = float(((pos >= thr).mean() + (neg < thr).mean()) / 2)
    return {
        "n": len(pos), "auc": round(auc, 4), "calibrated_threshold": round(thr, 4),
        "pos_cov_mean": round(float(pos.mean()), 4),
        "neg_cov_mean": round(float(neg.mean()), 4),
        "accept_rate_pos": round(float((pos >= thr).mean()), 4),
        "reject_rate_neg": round(float((neg < thr).mean()), 4),
        "balanced_acc": round(bal, 4),
    }, pos, neg, thr


def main():
    class_imgs = build_class_images()
    base_probe = recognize.LinearProbe.load(config.ARTIFACTS_DIR / "linear_probe.joblib")
    exp_probe = recognize.LinearProbe.load(config.ARTIFACTS_DIR / "linear_probe_expanded.joblib")
    recognize._ENGINE = recognize.CLIPEngine()

    menus = json.loads((config.DATA_DIR / "menus_breakfast.json").read_text(encoding="utf-8"))
    days = list(menus.items())
    # 각 날짜 canon 집합(겹침 최소 negative 선택용)
    canon_set = {d: {canon.canon(x) for x in mn} for d, mn in days}

    trays = []
    n_build_base, n_build_exp = 0, 0
    for d, menu in days:
        b = buildable(menu, class_imgs)
        if len([x for x in menu if x in set(data.load_index()["classes_ko"])]) >= 2:
            n_build_base += 1
        if len(b) < 2:
            continue
        n_build_exp += 1
        b = b[:6]
        tray = synth_tray.make_tray(b, seed=hash(d) % 9999)
        # negative: canon 겹침 최소인 다른 날
        my = {canon.canon(x) for x in [m for _, m in b]}
        cand = sorted(days, key=lambda kv: len(my & canon_set[kv[0]]))
        neg_menu = next(mn for dd, mn in cand if dd != d)
        trays.append((tray["image"], tray["boxes"], menu, neg_menu))

    print(f"구성 가능 날짜: base(143) {n_build_base}일 / 확장 {n_build_exp}일 (전체 {len(days)}일)")
    print(f"평가 트레이: {len(trays)}개\n")

    # 확장 probe를 실제 메뉴 분포로 임계 보정한 다음, 그 임계 그대로 base에도 써서 공정하게 비교
    exp_m, ep, en, best_thr = eval_probe(exp_probe, trays, "expanded", thr=None)
    base_m, bp, bn, _ = eval_probe(base_probe, trays, "base", thr=best_thr)
    print(f"[base 143]    {base_m}")
    print(f"[expanded]    {exp_m}")

    # 실제 메뉴 분포로 보정한 임계를 배포 임계로 저장(합성 기준보다 현실적)
    (config.ARTIFACTS_DIR / "calibrated_threshold.json").write_text(
        json.dumps({"DECISION_THRESHOLD": round(best_thr, 4),
                    "calibrated_on": "real_neis_menu_trays"}, indent=2))

    cov = json.loads((config.ARTIFACTS_DIR / "expand_report.json").read_text(encoding="utf-8"))["coverage"]

    out = {
        "buildable_days": {"base_143": n_build_base, "expanded": n_build_exp, "total": len(days)},
        "real_menu_tray_eval": {"base_143": base_m, "expanded": exp_m},
        "menu_coverage": cov,
    }
    (config.ARTIFACTS_DIR / "metrics_expanded.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # 그림: 커버리지 & AUC 비교
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(["base 143", "확장"], [cov["coverage_base_143"], cov["coverage_expanded"]],
              color=["#888", "#3a7"])
    ax[0].set_title("실제 NEIS 조식 메뉴 커버리지"); ax[0].set_ylim(0, 1)
    for i, v in enumerate([cov["coverage_base_143"], cov["coverage_expanded"]]):
        ax[0].text(i, v + 0.02, f"{v:.1%}", ha="center")
    ax[1].bar(["base 143", "확장"], [base_m["auc"], exp_m["auc"]], color=["#888", "#3a7"])
    ax[1].set_title("실제 메뉴 트레이 판정 AUC"); ax[1].set_ylim(0, 1)
    for i, v in enumerate([base_m["auc"], exp_m["auc"]]):
        ax[1].text(i, v + 0.02, f"{v:.3f}", ha="center")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "expand_compare.png", dpi=120); plt.close()

    print(f"\nNEIS 메뉴 커버리지: {cov['coverage_base_143']:.1%} -> {cov['coverage_expanded']:.1%}")
    print("저장: artifacts/metrics_expanded.json, figures/expand_compare.png")


if __name__ == "__main__":
    main()
