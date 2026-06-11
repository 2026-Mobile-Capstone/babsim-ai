"""메뉴 어휘를 한꺼번에 크게 늘린다. 미리 분류해 둔 결과로 canon 매핑 만들고, 신규 클래스 긁어와서 다시 학습.

입력은 data/vocab_classification.json (메뉴별로 decision/target/queries 들어있음).
여기서 dish->대표클래스 자동 매핑(canon_auto.json)을 뽑고, 새 클래스 이미지를
data/kfood_images/<신규>/aNN.jpg 로 모은 뒤, 통합 인덱스로 probe를 다시 학습해
배포용 probe랑 mass_expand_report.json 을 남긴다.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from babsim import canon, data, recognize, scrape, verify  # noqa: E402

IMG_DIR = config.DATA_DIR / "kfood_images"
EXP_INDEX = config.DATA_DIR / "kfood_index_expanded.json"


def safe(name):
    return name.replace("/", "_").replace(" ", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--want", type=int, default=15)
    ap.add_argument("--val-per-class", type=int, default=4)
    ap.add_argument("--min-keep", type=int, default=6)
    args = ap.parse_args()

    cls_data = json.loads((config.DATA_DIR / "vocab_classification.json").read_text(encoding="utf-8"))
    existing = set(json.loads(EXP_INDEX.read_text(encoding="utf-8"))["classes_ko"])

    # 1) canon_auto.json 만들기 (map이든 new든 전부 dish -> target 형태로)
    auto = {}
    new_targets = {}   # target -> set(queries)
    for r in cls_data:
        dish, dec, tgt = r["dish"], r["decision"], (r.get("target") or "").strip()
        if dec == "skip" or not tgt:
            continue
        auto[dish] = tgt
        if dec == "new" and tgt not in existing:
            new_targets.setdefault(tgt, [])
            for q in (r.get("queries") or []):
                if q not in new_targets[tgt]:
                    new_targets[tgt].append(q)
    (config.DATA_DIR / "canon_auto.json").write_text(
        json.dumps(auto, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"canon 자동매핑: {len(auto)}개 | 신규 후보 클래스: {len(new_targets)}개")

    # 2) 신규 클래스 스크래핑 (클래스별 병렬 다운로드)
    def scrape_one(item):
        tgt, queries = item
        d = IMG_DIR / safe(tgt)
        have = sorted(d.glob("a*.jpg")) if d.exists() else []
        if len(have) >= args.min_keep:
            return tgt, len(have)
        qs = queries + [tgt]  # 한글 원본도 시도
        imgs = scrape.fetch_images_fast(qs, want=args.want)
        if len(imgs) >= args.min_keep:
            d.mkdir(parents=True, exist_ok=True)
            for i, im in enumerate(imgs):
                im.save(d / f"a{i:02d}.jpg", "JPEG", quality=90)
        return tgt, len(imgs)

    counts = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for tgt, n in ex.map(scrape_one, new_targets.items()):
            counts[tgt] = n
            print(f"  {'[ok]' if n >= args.min_keep else '[skip]'} {tgt}: {n}장")
    kept = [t for t, n in counts.items() if n >= args.min_keep]
    print(f"신규 클래스 확정: {len(kept)}개")

    # 3) 통합 인덱스(기존 158 + 신규)
    base = json.loads(EXP_INDEX.read_text(encoding="utf-8"))
    index = {"train": list(base["train"]), "val": list(base["val"]),
             "classes_ko": list(base["classes_ko"])}
    for tgt in kept:
        d = IMG_DIR / safe(tgt)
        files = sorted(d.glob("a*.jpg"))
        if tgt in index["classes_ko"]:
            continue
        index["classes_ko"].append(tgt)
        for k, p in enumerate(files):
            rec = {"path": str(p.relative_to(config.ROOT)), "label_ko": tgt, "label_en": tgt}
            (index["val"] if k < args.val_per_class else index["train"]).append(rec)
    EXP_INDEX.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    classes = index["classes_ko"]
    print(f"통합 클래스 수: {len(classes)} (기존 158 + 신규 {len(classes) - 158})")

    # 4) 임베딩(large) + probe 재학습
    eng = recognize.CLIPEngine()
    from PIL import Image

    def embed(split):
        items = index[split]
        imgs = [Image.open(config.ROOT / r["path"]).convert("RGB") for r in items]
        emb = eng.encode_images(imgs)
        labs = [r["label_ko"] for r in items]
        return emb, labs

    tr_emb, tr_lab = embed("train")
    va_emb, va_lab = embed("val")
    cidx = {c: i for i, c in enumerate(classes)}
    tr_y = np.array([cidx[l] for l in tr_lab]); va_y = np.array([cidx[l] for l in va_lab])

    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(tr_emb, tr_y)
    proba = clf.predict_proba(va_emb)
    pf = np.zeros((len(va_y), len(classes))); pf[:, clf.classes_] = proba
    order = np.argsort(-pf, axis=1)
    top1 = float(np.mean(order[:, 0] == va_y)); top5 = float(np.mean((order[:, :5] == va_y[:, None]).any(1)))
    recognize.LinearProbe(clf, classes).save(config.ARTIFACTS_DIR / "linear_probe_expanded.joblib")

    # 5) 커버리지(canon_auto 반영)
    import importlib
    importlib.reload(canon)
    vocab = json.load(open(config.DATA_DIR / "menu_vocab.json"))
    tot = sum(vocab.values())
    cls_set = set(classes)
    cov = sum(c for d, c in vocab.items() if canon.canon(d) in cls_set)
    uniq_cov = sum(1 for d in vocab if canon.canon(d) in cls_set)

    report = {
        "n_classes": len(classes), "new_added": len(classes) - 158,
        "val_top1": round(top1, 4), "val_top5": round(top5, 4),
        "coverage_appearances": round(cov / tot, 4),
        "coverage_unique": round(uniq_cov / len(vocab), 4),
        "scrape_counts": counts,
    }
    (config.ARTIFACTS_DIR / "mass_expand_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 결과 ===")
    print(f"클래스 {len(classes)}개 | probe val top1 {top1:.3f}/top5 {top5:.3f}")
    print(f"NEIS 메뉴 커버리지(등장기준): {cov/tot:.1%} | 고유메뉴기준: {uniq_cov/len(vocab):.1%}")


if __name__ == "__main__":
    main()
