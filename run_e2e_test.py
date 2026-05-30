"""
run_e2e_test.py
===============
Proves the complete pipeline executes end-to-end WITHOUT the real dataset, by
generating a tiny synthetic KL set, then running: train -> evaluate -> infer.

This is a smoke test, not a performance test. It exists so you can verify the
plumbing works on any machine (CPU included) before the real Kaggle images
arrive. Synthetic data is deleted afterwards.

    python run_e2e_test.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))
import oa_pipeline as oa            # noqa: E402
import inference as inf             # noqa: E402

TMP = Path("data/_e2e")


def make_synth():
    rng = np.random.default_rng(0)
    for split, n in [("train", 10), ("val", 4), ("test", 4)]:
        for k in range(5):
            d = TMP / split / f"KL{k}"; d.mkdir(parents=True, exist_ok=True)
            for i in range(n):
                # grade-correlated brightness => a learnable signal exists
                arr = np.clip(rng.normal(30 + k * 45, 18, (64, 64, 3)), 0, 255)
                Image.fromarray(arr.astype("uint8")).save(d / f"{i}.png")


def main():
    print("== E2E TEST: synthetic data ==")
    make_synth()
    cfg = oa.RunConfig(img_size=64, batch_size=8, epochs=3,
                       data_root=str(TMP) + "/", out_dir="models/_e2e/")
    print("\n-- train --")
    oa.fit(cfg, patience=3)

    print("\n-- evaluate (test split) --")
    from torch.utils.data import DataLoader
    import torch
    _, eval_tf = oa.build_transforms(cfg)
    test_ds = oa.ImageFolderDataset(TMP / "test", eval_tf)
    loader = DataLoader(test_ds, batch_size=8, shuffle=False)
    model = oa.build_model(cfg)
    model.load_state_dict(torch.load("models/_e2e/best.pt", map_location="cpu"))
    acc, y, p, _ = oa.evaluate(model, loader, oa.get_device())
    m = oa.compute_metrics(y, p, cfg.class_names)
    print(f"   test acc={m['accuracy']:.3f}  QWK={m['quadratic_weighted_kappa']:.3f}")

    print("\n-- inference + cohort summary --")
    mdl, c = inf.load_model("models/_e2e/")
    df = inf.predict_folder(mdl, c, str(TMP / "test/KL3"))
    print(df[["image", "pred_label", "confidence", "needs_review"]].to_string(index=False))
    print(inf.cohort_summary(df).to_string(index=False))

    # cleanup
    shutil.rmtree(TMP, ignore_errors=True)
    shutil.rmtree("models/_e2e", ignore_errors=True)
    print("\n== E2E TEST PASSED ==")


if __name__ == "__main__":
    main()
