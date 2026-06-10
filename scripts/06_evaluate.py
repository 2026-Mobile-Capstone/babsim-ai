"""검증을 한 번에 돌려서 metrics.json이랑 그림들을 뽑는다.

크게 세 덩어리로 본다.
  A. 143클래스 닫힌 집합: zero-shot / linear-probe / CNN (03에서 만든 결과 로드)
  B. 메뉴 매칭 흉내: val 이미지에 [정답 + 실제 NEIS 메뉴 몇 개]를 후보로 줘서 1등 맞추는 비율. 후보 수 K 바꿔가며.
  C. 합성 급식판 전체 흐름: 메뉴=트레이(맞음) vs 메뉴=다른날(틀림)으로 점수 분포, ROC, 임계 보정, 판정 정확도.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import data, recognize, verify  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    plt.rcParams["font.family"] = "AppleGothic"   # 한글 폰트(macOS)
    plt.rcParams["axes.unicode_minus"] = False
except Exception:
    pass

RNG = random.Random(config.SEED)


# ---------------- B. 메뉴매칭 시뮬 ----------------
def menu_matching(engine, probe, classes):
    va_emb, va_lab, _ = recognize.embed_split_cached(engine, "val")
    va_proba = probe.predict_proba(va_emb)  # (N,143)

    vocab = json.loads((config.DATA_DIR / "menu_vocab.json").read_text(encoding="utf-8"))
    neis_names = list(vocab.keys())

    # 후보에 나올 이름(143클래스 + NEIS 메뉴) 텍스트 임베딩은 한 번만 계산해 두고 재활용
    all_names = list(dict.fromkeys(classes + neis_names))
    txt = engine.encode_texts(all_names)
    tidx = {n: i for i, n in enumerate(all_names)}
    cls_set = set(classes)

    results = {"with_probe": {}, "clip_only": {}}
    for K in (4, 6, 8):
        hit_p = hit_c = total = 0
        for i, true in enumerate(va_lab):
            for _ in range(5):  # distractor 랜덤 5회
                distract = RNG.sample([n for n in neis_names if n != true], K - 1)
                menu = [true] + distract
                RNG.shuffle(menu)
                cols = [tidx[m] for m in menu]
                sim = va_emb[i:i + 1] @ txt[cols].T          # (1,K)
                proba = va_proba[i:i + 1]
                match = recognize.match_matrix(sim, menu, probe, proba)
                hit_p += (menu[int(np.argmax(match[0]))] == true)
                hit_c += (menu[int(np.argmax(sim[0]))] == true)
                total += 1
        results["with_probe"][f"K={K}"] = round(hit_p / total, 4)
        results["clip_only"][f"K={K}"] = round(hit_c / total, 4)
        print(f"[메뉴매칭] K={K}: with_probe={hit_p/total:.3f}  clip_only={hit_c/total:.3f}  (n={total})")
    return results


# ---------------- C. 합성 급식판 end-to-end ----------------
def tray_eval(engine, probe, classes):
    from PIL import Image

    from sklearn.metrics import roc_auc_score, roc_curve

    manifest = json.loads(
        (config.DATA_DIR / "synth_trays" / "manifest.json").read_text(encoding="utf-8")
    )
    # 결정에 쓰는 coverage랑, probe 없이 CLIP만으로 봤을 때 점수(mean_cosine) 둘 다 모아둔다
    cov = {"pos": [], "neg": [], "hard": []}
    cos = {"pos": [], "neg": [], "hard": []}
    for rec in manifest:
        img = Image.open(config.ROOT / rec["image"]).convert("RGB")
        true = rec["dishes"]
        boxes = [tuple(b) for b in rec["boxes"]]
        others = [c for c in classes if c not in true]
        keep = max(1, len(true) // 2)
        menus = {
            "pos": true,
            "neg": RNG.sample(others, len(true)),
            "hard": RNG.sample(true, keep) + RNG.sample(others, len(true) - keep),
        }
        for tag, menu in menus.items():
            r = verify.verify(img, menu, engine, probe, boxes=boxes)
            cov[tag].append(r.coverage)
            cos[tag].append(r.mean_cosine)

    pos = np.array(cov["pos"]); neg = np.array(cov["neg"]); hard = np.array(cov["hard"])

    def auc(p, n):
        return float(roc_auc_score(np.r_[np.ones_like(p), np.zeros_like(n)], np.r_[p, n]))

    auc_neg = auc(pos, neg)
    auc_hard = auc(pos, hard)
    # probe 안 쓰고 CLIP만 썼을 때 (학습 안 한 음식에도 통하는, 좀 더 보수적인 하한)
    cp, cn, ch = np.array(cos["pos"]), np.array(cos["neg"]), np.array(cos["hard"])
    auc_neg_cliponly = auc(cp, cn)
    auc_hard_cliponly = auc(cp, ch)

    # 결정피처=coverage, 임계 보정(pos vs neg+hard 합쳐 균형정확도 최대)
    allneg = np.r_[neg, hard]
    y = np.r_[np.ones_like(pos), np.zeros_like(allneg)]
    s = np.r_[pos, allneg]
    fpr, tpr, thr = roc_curve(y, s)
    best_thr = float(thr[int(np.argmax(tpr - fpr))])

    def acc(scores, want_accept, t):
        d = np.array(scores) >= t
        return float((d if want_accept else ~d).mean())

    acc_pos = acc(pos, True, best_thr)
    acc_neg = acc(neg, False, best_thr)
    acc_hard = acc(hard, False, best_thr)
    overall = float(np.r_[(pos >= best_thr), (allneg < best_thr)].mean())

    metrics = {
        "n_trays": len(manifest),
        "decision_feature": "coverage(메뉴 검출 비율)",
        "auc_pos_vs_neg": round(auc_neg, 4),
        "auc_pos_vs_hardneg": round(auc_hard, 4),
        "auc_pos_vs_neg_CLIPonly": round(auc_neg_cliponly, 4),
        "auc_pos_vs_hardneg_CLIPonly": round(auc_hard_cliponly, 4),
        "calibrated_threshold": round(best_thr, 4),
        "accept_rate_positive": round(acc_pos, 4),
        "reject_rate_negative": round(acc_neg, 4),
        "reject_rate_hard_negative": round(acc_hard, 4),
        "overall_decision_acc": round(overall, 4),
        "pos_coverage_mean": round(float(pos.mean()), 4),
        "neg_coverage_mean": round(float(neg.mean()), 4),
        "hard_coverage_mean": round(float(hard.mean()), 4),
    }
    print(f"[합성 트레이] AUC(easy)={auc_neg:.3f} AUC(hard)={auc_hard:.3f} "
          f"(CLIP-only {auc_neg_cliponly:.3f}/{auc_hard_cliponly:.3f}) "
          f"thr={best_thr:.2f} acc(pos)={acc_pos:.2f} acc(neg)={acc_neg:.2f} acc(hard)={acc_hard:.2f}")

    # ---- 그림 ----
    auc_combined = auc(pos, allneg)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"coverage AUC={auc_combined:.3f}")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("FPR"); plt.ylabel("TPR")
    plt.title("합성 급식판 '먹음여부' 판정 ROC (pos vs neg+hard)")
    plt.legend(); plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "tray_roc.png", dpi=120); plt.close()

    plt.figure(figsize=(7, 4))
    bins = np.linspace(0, 1.0001, 16)
    plt.hist(pos, bins=bins, alpha=0.6, label="positive(메뉴일치)")
    plt.hist(neg, bins=bins, alpha=0.6, label="negative(다른날)")
    plt.hist(hard, bins=bins, alpha=0.5, label="hard-neg(절반겹침)")
    plt.axvline(best_thr, color="red", ls="--", label=f"임계={best_thr:.2f}")
    plt.xlabel("coverage (메뉴 검출 비율)"); plt.ylabel("트레이 수")
    plt.title("coverage 분포 (positive vs negative)")
    plt.legend(); plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "tray_score_hist.png", dpi=120); plt.close()

    return metrics


def plot_closedset(closed):
    labels = ["zero-shot", "linear-probe", "CNN fine-tune"]
    t1 = [closed["clip_zeroshot"]["top1"], closed["clip_linear_probe"]["top1"],
          closed.get("cnn_finetune_best", {}).get("top1", 0)]
    t5 = [closed["clip_zeroshot"]["top5"], closed["clip_linear_probe"]["top5"],
          closed.get("cnn_finetune_best", {}).get("top5", 0)]
    x = np.arange(len(labels))
    plt.figure(figsize=(7, 4.5))
    plt.bar(x - 0.2, t1, 0.4, label="top-1")
    plt.bar(x + 0.2, t5, 0.4, label="top-5")
    plt.xticks(x, labels); plt.ylim(0, 1.0); plt.ylabel("정확도")
    plt.title("폐쇄집합 143클래스 인식 정확도")
    for xi, v in zip(x - 0.2, t1):
        plt.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    for xi, v in zip(x + 0.2, t5):
        plt.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    plt.legend(); plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "closedset_bar.png", dpi=120); plt.close()


def plot_menu_matching(mm):
    Ks = [int(k.split("=")[1]) for k in mm["with_probe"]]
    plt.figure(figsize=(6, 4))
    for key, mark in [("with_probe", "o-"), ("clip_only", "s--")]:
        accs = list(mm[key].values())
        plt.plot(Ks, accs, mark, label=key)
        for k, a in zip(Ks, accs):
            plt.text(k, a + 0.012, f"{a:.2f}", ha="center", fontsize=8)
    plt.xlabel("메뉴 후보 수 K"); plt.ylabel("1위 적중률"); plt.legend()
    plt.ylim(0, 1.02); plt.title("오픈보캐뷸러리 메뉴매칭 정확도 (실제 NEIS distractor)")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "menu_matching.png", dpi=120); plt.close()


def main():
    classes = data.load_index()["classes_ko"]
    engine = recognize.CLIPEngine()
    probe = recognize.LinearProbe.load(config.ARTIFACTS_DIR / "linear_probe.joblib")

    closed = json.loads((config.ARTIFACTS_DIR / "metrics_closedset.json").read_text(encoding="utf-8"))

    print("\n--- B. 메뉴매칭 시뮬 ---")
    mm = menu_matching(engine, probe, classes)
    print("\n--- C. 합성 급식판 end-to-end ---")
    tray = tray_eval(engine, probe, classes)

    plot_closedset(closed)
    plot_menu_matching(mm)

    metrics = {
        "closed_set_143way": {
            "clip_zeroshot": closed["clip_zeroshot"],
            "clip_linear_probe": closed["clip_linear_probe"],
            "cnn_finetune_best": closed.get("cnn_finetune_best"),
        },
        "open_vocab_menu_matching": mm,
        "synthetic_tray_verification": tray,
    }
    (config.ARTIFACTS_DIR / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== 전체 검증 요약 (artifacts/metrics.json) ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))

    # 보정된 임계를 config 반영용으로 저장
    (config.ARTIFACTS_DIR / "calibrated_threshold.json").write_text(
        json.dumps({"DECISION_THRESHOLD": tray["calibrated_threshold"]}, indent=2)
    )


if __name__ == "__main__":
    main()
