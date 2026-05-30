"""
app.py — Streamlit UI for the Arthritis OA KL-grading pipeline
==============================================================
Offline, clinic-facing front-end for the trained models. Upload knee X-ray(s),
get the predicted Kellgren-Lawrence grade with a confidence score, a
`needs_review` flag for low-confidence cases, and (for a batch) a cohort summary
you can download as CSV.

RESEARCH PROTOTYPE — NOT A MEDICAL DEVICE. Every prediction is a decision-support
signal that must be reviewed by a qualified clinician.

Run:
    pip install streamlit
    streamlit run app.py
"""
from __future__ import annotations
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import torch

# Make the pipeline importable (src/ holds oa_pipeline.py).
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from oa_pipeline import RunConfig, build_transforms, get_device  # noqa: E402

KL_DESCRIPTIONS = {
    "KL0": "None — no OA features",
    "KL1": "Doubtful — possible osteophyte, doubtful joint-space narrowing",
    "KL2": "Minimal — definite osteophytes, possible narrowing",
    "KL3": "Moderate — multiple osteophytes, definite narrowing",
    "KL4": "Severe — large osteophytes, marked narrowing, sclerosis",
}
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- #
# Model loading (offline-safe: build architecture WITHOUT downloading ImageNet
# weights, then load our trained checkpoint). Cached so it loads once.
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_model(model_dir: str):
    md = Path(model_dir)
    cfg = RunConfig(**json.loads((md / "config.json").read_text()))
    # Construct the exact backbone with random init (no internet needed); the
    # trained weights are loaded right after, so ImageNet init is irrelevant.
    try:
        import timm
        model = timm.create_model(cfg.backbone, pretrained=False,
                                  num_classes=cfg.num_classes)
    except Exception:
        from torchvision import models
        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, cfg.num_classes)
    state = torch.load(md / "best.pt", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def discover_samples() -> dict[str, Path]:
    """Find bundled sample X-rays in samples/ (named <TrueGrade>_sampleN.png)."""
    out = {}
    sdir = ROOT / "samples"
    if sdir.exists():
        for p in sorted(sdir.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                out[p.name] = p
    return out


def discover_models() -> dict[str, str]:
    """Find every models/<name>/ dir holding best.pt + config.json."""
    out = {}
    models_root = ROOT / "models"
    if models_root.exists():
        for d in sorted(models_root.iterdir()):
            if (d / "best.pt").exists() and (d / "config.json").exists():
                out[d.name] = str(d)
    return out


@torch.no_grad()
def predict_images(model, cfg, items, threshold: float):
    """items: list of (name, PIL.Image). Returns a tidy DataFrame + raw probs."""
    device = get_device(); model.to(device)
    _, eval_tf = build_transforms(cfg)
    rows, prob_mat = [], []
    for name, img in items:
        x = eval_tf(img.convert("RGB")).unsqueeze(0).to(device)
        prob = torch.softmax(model(x), 1).cpu().numpy()[0]
        grade = int(prob.argmax())
        prob_mat.append(prob)
        rows.append({
            "image": name,
            "pred_grade": grade,
            "pred_label": cfg.class_names[grade],
            "confidence": float(prob.max()),
            "needs_review": bool(prob.max() < threshold),
            **{f"p_{cfg.class_names[i]}": float(prob[i])
               for i in range(len(prob))},
        })
    return pd.DataFrame(rows), np.array(prob_mat)


def cohort_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "n_images": len(df),
        "mean_grade": round(df["pred_grade"].mean(), 3),
        "median_grade": df["pred_grade"].median(),
        "pct_moderate_severe_KLge2": round((df["pred_grade"] >= 2).mean() * 100, 1),
        "pct_flagged_for_review": round(df["needs_review"].mean() * 100, 1),
    }])


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="Knee OA — KL Grading", page_icon="🦴",
                   layout="wide")

st.title("🦴 Knee Osteoarthritis — KL Grading")
st.caption("Offline decision-support for knee X-ray Kellgren–Lawrence grading "
           "(KL0–KL4). Harargee Lixaa Zone Health Center.")

st.warning(
    "⚠️ **Research prototype — not a medical device.** Every prediction is a "
    "decision-support signal that **must be reviewed by a qualified clinician.** "
    "Low-confidence cases are flagged `needs_review`.", icon="⚠️")

models = discover_models()
with st.sidebar:
    st.header("⚙️ Settings")
    if not models:
        st.error("No trained models found under `models/`. Train one first:\n\n"
                 "`modal run modal_app.py::train`")
        st.stop()
    model_name = st.selectbox("Model", list(models.keys()),
                              help="Each folder is one trained backbone.")
    threshold = st.slider("Review threshold (confidence below → flag)",
                          0.0, 1.0, 0.60, 0.05)
    model, cfg = load_model(models[model_name])
    st.success(f"Loaded **{cfg.backbone}**")
    st.caption(f"Classes: {', '.join(cfg.class_names)}  ·  "
               f"img {cfg.img_size}px  ·  device `{get_device().type}`")
    # Show the model's recorded validation metrics if present.
    vm = Path(models[model_name]) / "val_metrics.json"
    if vm.exists():
        m = json.loads(vm.read_text())
        st.metric("Val accuracy", f"{m.get('accuracy', 0):.3f}")
        st.metric("Val quadratic-weighted κ",
                  f"{m.get('quadratic_weighted_kappa', 0):.3f}")

tab_single, tab_batch = st.tabs(["🔍 Single image", "📊 Batch / cohort"])

# ---- Single image -------------------------------------------------------- #
samples = discover_samples()
with tab_single:
    up = st.file_uploader("Upload a knee X-ray", type=[e[1:] for e in IMG_EXTS],
                          accept_multiple_files=False, key="single")

    # Or pick one of the bundled held-out test samples (true grade in the name).
    sample_name, sample_path = None, None
    if samples:
        st.markdown("**…or try a bundled sample** "
                    "*(real held-out test X-rays — true grade is in the filename)*")
        choice = st.selectbox("Sample image", ["— none —"] + list(samples.keys()),
                              key="single_sample")
        if choice != "— none —":
            sample_name, sample_path = choice, samples[choice]

    src_name, src_img = None, None
    if up is not None:
        src_name, src_img = up.name, Image.open(up)
    elif sample_path is not None:
        src_name, src_img = sample_name, Image.open(sample_path)

    if src_img is not None:
        img = src_img
        up = type("S", (), {"name": src_name})()  # lightweight shim for caption
        df, probs = predict_images(model, cfg, [(src_name, img)], threshold)
        row, prob = df.iloc[0], probs[0]
        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(img, caption=up.name, use_container_width=True)
        with c2:
            grade = row["pred_label"]
            st.subheader(f"Predicted: **{grade}**")
            st.caption(KL_DESCRIPTIONS.get(grade, ""))
            st.metric("Confidence", f"{row['confidence']*100:.1f}%")
            # If this is a bundled sample, its true grade is the filename prefix.
            true_grade = src_name.split("_")[0] if sample_path is not None else None
            if true_grade in cfg.class_names:
                if true_grade == grade:
                    st.success(f"✔ Matches true grade **{true_grade}**", icon="✅")
                else:
                    st.warning(f"True grade is **{true_grade}** "
                               f"(off by {abs(int(true_grade[2]) - int(grade[2]))})",
                               icon="⚠️")
            if row["needs_review"]:
                st.error("🔬 **Flagged for clinician review** "
                         "(confidence below threshold).", icon="🔬")
            else:
                st.success("Confidence above review threshold.", icon="✅")
            st.markdown("**Class probabilities**")
            st.bar_chart(pd.DataFrame({"probability": prob},
                                      index=cfg.class_names))

# ---- Batch / cohort ------------------------------------------------------ #
with tab_batch:
    ups = st.file_uploader("Upload one or more knee X-rays",
                           type=[e[1:] for e in IMG_EXTS],
                           accept_multiple_files=True, key="batch")
    use_samples = False
    if samples:
        use_samples = st.button(f"📁 Load all {len(samples)} bundled samples",
                                key="batch_samples")

    items = None
    if ups:
        items = [(u.name, Image.open(u)) for u in ups]
    elif use_samples:
        items = [(n, Image.open(p)) for n, p in samples.items()]

    if items:
        with st.spinner(f"Scoring {len(items)} image(s)…"):
            df, _ = predict_images(model, cfg, items, threshold)

        st.subheader("Cohort summary")
        summ = cohort_summary(df)
        s = summ.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Images", int(s["n_images"]))
        m2.metric("Mean grade", s["mean_grade"])
        m3.metric("% moderate–severe (KL≥2)",
                  f"{s['pct_moderate_severe_KLge2']}%")
        m4.metric("% flagged for review", f"{s['pct_flagged_for_review']}%")

        cda, cdb = st.columns([1, 1])
        with cda:
            st.markdown("**Grade distribution**")
            dist = (df["pred_label"].value_counts()
                    .reindex(cfg.class_names, fill_value=0))
            st.bar_chart(dist)
        with cdb:
            st.markdown("**Per-image predictions**")
            st.dataframe(
                df.style.apply(
                    lambda r: ["background-color: #5a1f1f"
                               if r["needs_review"] else "" for _ in r],
                    axis=1),
                use_container_width=True, height=320)

        st.download_button(
            "⬇️ Download predictions CSV",
            df.to_csv(index=False).encode(),
            file_name=f"oa_predictions_{model_name}.csv", mime="text/csv")
    else:
        st.info("Upload multiple images to get a cohort summary, grade "
                "distribution, and a downloadable CSV. Add `patient_id` / `date` "
                "to the CSV afterwards to chart grade over time or across groups.")
