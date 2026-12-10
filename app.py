from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from skimage import exposure
from skimage.feature import hog

BASE = Path(__file__).parent
# new notebook saves HOG_model.pkl; the older notebook saved HOG_knn.pkl
_candidates = [BASE / "models" / "HOG_model.pkl", BASE / "models" / "HOG_knn.pkl"]
MODEL_PATH = next((p for p in _candidates if p.exists()), _candidates[0])
CONFIG_PATH = BASE / "models" / "hog_config.pkl"

CAT_COLOR = "#e0702b"
DOG_COLOR = "#2f7d6d"
ACCENT = "#8a5a35"

# ----------------------------------------------------------------------------
# Page config + CSS
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800;900&family=Fredoka:wght@500;600;700&display=swap');

html, body, [class*="css"] {{ font-family: 'Nunito', sans-serif; }}
:root {{ color-scheme: light; }}

/* ---------- page: warm cream with soft paw-print dots ---------- */
.stApp {{
    background:
        radial-gradient(circle at 8% 12%, rgba(224,112,43,0.10) 0, transparent 22%),
        radial-gradient(circle at 92% 8%, rgba(47,125,109,0.12) 0, transparent 24%),
        radial-gradient(circle at 85% 90%, rgba(138,90,53,0.10) 0, transparent 22%),
        #fdf6e9;
    color: #3a2f27;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 2rem; padding-bottom: 3rem; max-width: 1200px; }}

/* ---------- text: always dark & clear on the light background ---------- */
.stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp div {{ color: #3a2f27; }}
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {{ color: #3a2f27; font-weight: 600; }}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {{ color: #6b5b4d !important; font-weight: 600; }}
h1, h2, h3, h4, h5 {{ font-family: 'Fredoka', sans-serif; color: #3a2f27 !important; letter-spacing: .01em; }}

/* ---------- hero ---------- */
.hero {{
    position: relative; overflow: hidden;
    background: linear-gradient(120deg, #2f7d6d 0%, #4a9a6a 55%, #e0702b 130%);
    border-radius: 28px;
    padding: 2.4rem 2.6rem;
    margin-bottom: 1.6rem;
    box-shadow: 0 14px 34px rgba(47,125,109,0.28);
}}
.hero::after {{
    content: "🐾 🐾 🐾"; position: absolute; right: 2rem; top: 1rem;
    font-size: 2.4rem; letter-spacing: .6rem; opacity: .22; transform: rotate(-12deg);
}}
.hero h1 {{
    font-family: 'Fredoka', sans-serif; font-size: 2.7rem; font-weight: 700; margin: 0 0 .4rem 0;
    color: #ffffff !important; -webkit-text-fill-color: #ffffff;
}}
.hero p {{ font-size: 1.08rem; color: #f3fff6 !important; margin: 0; font-weight: 600; }}
.badge {{
    display: inline-block; padding: .28rem .9rem; margin: 1rem .5rem 0 0;
    border-radius: 999px; font-size: .8rem; font-weight: 800;
    background: rgba(255,255,255,0.20); border: 1px solid rgba(255,255,255,0.55); color: #ffffff !important;
}}

/* ---------- cards ---------- */
.card {{
    background: #ffffff;
    border: 2px solid #f1e3cc;
    border-radius: 22px; padding: 1.4rem 1.6rem;
    box-shadow: 0 6px 18px rgba(138,90,53,0.10);
}}
.card h4 {{ margin-top: 0; color: {ACCENT} !important; }}

/* ---------- metric tiles ---------- */
.tile {{
    background: #ffffff;
    border: 2px solid #f1e3cc;
    border-radius: 20px; padding: 1.1rem 1.3rem; text-align: center;
    box-shadow: 0 6px 16px rgba(138,90,53,0.08);
    transition: transform .2s ease, border-color .2s ease;
}}
.tile:hover {{ transform: translateY(-4px); border-color: {CAT_COLOR}; }}
.tile .v {{ font-family: 'Fredoka', sans-serif; font-size: 1.7rem; font-weight: 700; color: {ACCENT} !important; }}
.tile .l {{ font-size: .75rem; font-weight: 800; letter-spacing: .08em; text-transform: uppercase; color: #8a7a6b !important; }}

/* ---------- result card ---------- */
.result {{
    border-radius: 26px; padding: 1.8rem; text-align: center;
    animation: pop .45s ease; box-shadow: 0 10px 26px rgba(0,0,0,0.10);
}}
.result.cat {{ background: linear-gradient(145deg, #fff1e3, #ffd9b8); border: 3px solid {CAT_COLOR}; }}
.result.dog {{ background: linear-gradient(145deg, #e6f6ef, #bfe5d6); border: 3px solid {DOG_COLOR}; }}
.result .emoji {{ font-size: 4.2rem; line-height: 1; }}
.result .label {{ font-family: 'Fredoka', sans-serif; font-size: 2.2rem; font-weight: 700; margin-top: .4rem; letter-spacing: .04em; }}
.result.cat .label {{ color: {CAT_COLOR} !important; }}
.result.dog .label {{ color: {DOG_COLOR} !important; }}
.result .conf {{ color: #4d3f34 !important; margin-top: .2rem; font-weight: 700; }}
@keyframes pop {{ from {{ transform: scale(.92); opacity: 0; }} to {{ transform: scale(1); opacity: 1; }} }}

/* ---------- probability bar ---------- */
.pbar {{ display: flex; height: 18px; border-radius: 999px; overflow: hidden; margin: 1rem 0 .4rem 0; background: #eadfcf; }}
.pbar .c {{ background: linear-gradient(90deg, #c85a17, {CAT_COLOR}); }}
.pbar .d {{ background: linear-gradient(90deg, {DOG_COLOR}, #1f5f52); }}
.plabels {{ display: flex; justify-content: space-between; font-size: .88rem; font-weight: 800; color: #4d3f34 !important; }}

/* ---------- neighbour votes ---------- */
.votes {{ display: flex; gap: .7rem; justify-content: center; margin-top: .6rem; }}
.vote {{
    width: 58px; height: 58px; border-radius: 18px; display: flex; align-items: center; justify-content: center;
    font-size: 1.8rem; background: #ffffff; border: 2px solid #eadfcf;
}}
.vote.cat {{ border-color: {CAT_COLOR}; background: #fff1e3; }}
.vote.dog {{ border-color: {DOG_COLOR}; background: #e6f6ef; }}

/* ---------- images ---------- */
[data-testid="stImage"] img {{
    border-radius: 22px; border: 4px solid #ffffff;
    box-shadow: 0 10px 26px rgba(138,90,53,0.22);
}}

/* ---------- file uploader ---------- */
[data-testid="stFileUploader"] section {{
    background: #ffffff; border: 3px dashed {DOG_COLOR};
    border-radius: 22px; padding: 1.4rem;
}}
[data-testid="stFileUploader"] section:hover {{ border-color: {CAT_COLOR}; background: #fffaf2; }}
[data-testid="stFileUploader"] section * {{ color: #3a2f27 !important; font-weight: 700; }}
[data-testid="stFileUploader"] section small {{ color: #6b5b4d !important; }}
[data-testid="stFileUploader"] button {{ background: {DOG_COLOR} !important; border: none; border-radius: 12px; }}
[data-testid="stFileUploader"] button, [data-testid="stFileUploader"] button * {{ color: #ffffff !important; }}
[data-testid="stFileUploaderFile"] * {{ color: #3a2f27 !important; }}

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button {{
    border-radius: 16px; font-weight: 800; border: 2px solid {DOG_COLOR};
    background: #ffffff; color: {DOG_COLOR} !important; transition: all .2s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: {DOG_COLOR}; color: #ffffff !important; transform: translateY(-2px);
}}
.stButton > button[kind="primary"] {{
    background: linear-gradient(90deg, {CAT_COLOR}, #f0a04b); border: none;
    box-shadow: 0 6px 18px rgba(224,112,43,.35);
}}
.stButton > button[kind="primary"], .stButton > button[kind="primary"] * {{ color: #ffffff !important; }}

/* ---------- tabs ---------- */
.stTabs [data-baseweb="tab-list"] {{ gap: 8px; border-bottom: 2px solid #f1e3cc; }}
.stTabs [data-baseweb="tab"] {{
    background: #ffffff; border-radius: 14px 14px 0 0; padding: .6rem 1.3rem; font-weight: 800;
    color: #6b5b4d !important; border: 2px solid #f1e3cc; border-bottom: none;
}}
.stTabs [aria-selected="true"] {{ background: {DOG_COLOR} !important; color: #ffffff !important; border-color: {DOG_COLOR}; }}
.stTabs [aria-selected="true"] * {{ color: #ffffff !important; }}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #e3f1e6, #f6ecd8);
    border-right: 2px solid #f1e3cc;
}}
section[data-testid="stSidebar"] * {{ color: #3a2f27 !important; font-weight: 600; }}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ color: {DOG_COLOR} !important; font-weight: 700; }}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {{ color: #6b5b4d !important; }}

/* ---------- alerts / tables ---------- */
[data-testid="stAlert"] {{ border-radius: 16px; }}
[data-testid="stAlert"] * {{ color: #3a2f27 !important; }}
[data-testid="stDataFrame"] {{ color-scheme: light; border-radius: 16px; overflow: hidden; }}

.small {{ color: #6b5b4d !important; font-size: .88rem; font-weight: 600; }}
.card p, .card li {{ color: #6b5b4d !important; }}
hr {{ border-color: #f1e3cc !important; }}
footer {{ visibility: hidden; }}
#MainMenu {{ visibility: hidden; }}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Loading + preprocessing
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading model…")
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    config = joblib.load(CONFIG_PATH)
    return model, config


def load_image(file) -> Image.Image:
    """Open an uploaded file, fix phone rotation, flatten transparency -> RGB."""
    img = ImageOps.exif_transpose(Image.open(file))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return img.convert("RGB")


def resize_img(img, size, mode):
    """Same resize rules as the training notebook. size = (width, height)."""
    h, w = img.shape[:2]
    if mode == "auto":
        interp = cv2.INTER_AREA if (w > size[0] or h > size[1]) else cv2.INTER_LINEAR
    else:  # "linear" = settings of the older notebook (plain cv2.resize)
        interp = cv2.INTER_LINEAR
    return cv2.resize(img, size, interpolation=interp)


def extract_hog(img: Image.Image, cfg: dict, visualize: bool = False):
    """Exactly the notebook's extract_features(): resize colour -> grayscale (uint8) -> HOG."""
    size = tuple(cfg["image_size"])
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    small = resize_img(rgb, size, cfg.get("interpolation", "linear"))
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)          # uint8, 0-255 like cv2.imread pipeline
    return hog(
        gray,
        orientations=cfg["orientations"],
        pixels_per_cell=tuple(cfg["pixels_per_cell"]),
        cells_per_block=tuple(cfg["cells_per_block"]),
        block_norm=cfg["block_norm"],
        transform_sqrt=cfg.get("transform_sqrt", False),
        visualize=visualize,
    ), gray


def describe_model(model):
    """Short, human readable description of whatever classifier is inside the pipeline."""
    last = list(model.named_steps.values())[-1]
    kind = type(last).__name__
    if kind == "KNeighborsClassifier":
        return f"KNN (k={last.n_neighbors}, {last.metric})"
    if kind == "SVC":
        return f"SVM ({last.kernel}, C={last.C})"
    if kind == "LogisticRegression":
        return f"Logistic Regression (C={last.C})"
    return kind


def predict(img, model, cfg, class_names):
    """Returns (label, probs{name: p}, neighbour_labels or None, mean_neighbour_distance or None, hog_vis)."""
    (features, hog_img), gray = extract_hog(img, cfg, visualize=True)
    features = features.reshape(1, -1)

    proba = model.predict_proba(features)[0]
    classes = list(model.classes_)
    probs = {class_names[int(c)]: float(p) for c, p in zip(classes, proba)}
    label = max(probs, key=probs.get)

    votes, mean_dist = None, None
    if "knn" in model.named_steps:                      # only KNN has neighbours to show
        try:
            knn = model.named_steps["knn"]
            x = features
            for name, step in list(model.named_steps.items())[:-1]:
                x = step.transform(x)
            dist, idx = knn.kneighbors(x)
            votes = [class_names[int(knn.classes_[knn._y[i]])] for i in idx[0]]
            mean_dist = float(dist[0].mean())
        except Exception:
            votes, mean_dist = None, None
    return label, probs, votes, mean_dist, (hog_img, gray)


def hog_picture(hog_img):
    return exposure.rescale_intensity(hog_img, in_range=(0, float(hog_img.max()) or 1.0), out_range=(0, 1))


EMOJI = {"Cat": "🐱", "Dog": "🐶"}


def result_card(label, confidence):
    cls = label.lower()
    return f"""
    <div class="result {cls}">
        <div class="emoji">{EMOJI[label]}</div>
        <div class="label">IT'S A {label.upper()}!</div>
        <div class="conf">Model confidence: <b>{confidence:.0%}</b></div>
    </div>"""


def prob_bar(p_cat, p_dog):
    return f"""
    <div class="pbar"><div class="c" style="width:{p_cat*100:.1f}%"></div><div class="d" style="width:{p_dog*100:.1f}%"></div></div>
    <div class="plabels"><span>🐱 Cat {p_cat:.0%}</span><span>Dog {p_dog:.0%} 🐶</span></div>"""


def votes_html(votes):
    cells = "".join(f'<div class="vote {v.lower()}">{EMOJI[v]}</div>' for v in votes)
    return f'<div class="votes">{cells}</div>'


def tile(value, label):
    return f'<div class="tile"><div class="v">{value}</div><div class="l">{label}</div></div>'


# ----------------------------------------------------------------------------
# Guard: files present?
# ----------------------------------------------------------------------------
missing = [p.name for p in (MODEL_PATH, CONFIG_PATH) if not p.exists()]
if missing:
    st.error(f"Missing file(s): {', '.join(missing)}. Put them in the 'models' folder next to app.py.")
    st.stop()

model, cfg = load_artifacts()
clf_text = describe_model(model)
is_knn = "knn" in model.named_steps

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🐾 Pet Classifier")
    st.caption("Cat vs Dog image recognition")
    st.divider()

    st.markdown("### ⚙️ Settings")
    mapping = st.radio(
        "Label encoding used in training",
        ["0 = Cat, 1 = Dog", "0 = Dog, 1 = Cat"],
        help="Pick the one that matches how you encoded the classes (alphabetical order gives 0 = Cat).",
    )
    class_names = {0: "Cat", 1: "Dog"} if mapping.startswith("0 = Cat") else {0: "Dog", 1: "Cat"}
    show_hog = st.toggle("Show HOG feature view", value=True)
    min_conf = st.slider("Low-confidence warning below", 0.5, 1.0, 0.67, 0.01,
                         help="Show a warning when the model's confidence is lower than this value.")
    st.divider()

    st.markdown("### 🧠 Model")
    st.markdown(
        f"""
        - **Features:** HOG ({model.n_features_in_:,} values)
        - **Pipeline:** {' → '.join(model.named_steps.keys())}
        - **Classifier:** {clf_text}
        - **Input size:** {cfg['image_size'][0]}×{cfg['image_size'][1]} px
        """
    )
    st.divider()
    st.caption("Built with Streamlit · scikit-learn · scikit-image")

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>🐾 Cat vs Dog Classifier</h1>
        <p>Upload a photo of a cat or a dog and the model will tell you which one it is,
        and show you how it "saw" the image.</p>
        <span class="badge">HOG features</span><span class="badge">K-Nearest Neighbours</span>
        <span class="badge">Instant prediction</span><span class="badge">Explainable</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_about = st.tabs(["🔮 Classify Image", "🗂️ Batch Classify", "ℹ️ How it works"])

# ----------------------------------------------------------------------------
# Tab 1 - single image
# ----------------------------------------------------------------------------
with tab_single:
    up = st.file_uploader(
        "Drop an image here",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        label_visibility="collapsed",
        key="single",
    )
    st.caption("Supported: JPG, PNG, WEBP, BMP · Clear photos with a single animal work best.")

    if up is None:
        st.info("👆 Upload a cat or dog photo to get started.")
    else:
        try:
            img = load_image(up)
        except Exception:
            st.error("Sorry, that file couldn't be read as an image. Please try another one.")
            st.stop()

        with st.spinner("Analyzing image…"):
            label, probs, votes, mean_dist, (hog_img, gray) = predict(img, model, cfg, class_names)

        conf = probs[label]
        left, right = st.columns([1, 1.1], gap="large")

        with left:
            st.image(img, caption=up.name, use_container_width=True)

        with right:
            st.markdown(result_card(label, conf), unsafe_allow_html=True)
            st.markdown(prob_bar(probs.get("Cat", 0.0), probs.get("Dog", 0.0)), unsafe_allow_html=True)
            if conf < min_conf:
                st.warning("The model is not very sure about this one. "
                           "Try a clearer, closer photo with the animal facing the camera.")

            if votes:
                st.markdown(f"##### 🗳️ How the {len(votes)} nearest neighbours voted")
                st.markdown(votes_html(votes), unsafe_allow_html=True)
                st.write("")

            t1, t2, t3 = st.columns(3)
            t1.markdown(tile(f"{img.width}×{img.height}", "Original size"), unsafe_allow_html=True)
            t2.markdown(tile(f"{model.n_features_in_:,}", "HOG features"), unsafe_allow_html=True)
            if mean_dist is not None:
                t3.markdown(tile(f"{mean_dist:.1f}", "Avg. distance"), unsafe_allow_html=True)
            else:
                t3.markdown(tile(clf_text.split(" ")[0], "Classifier"), unsafe_allow_html=True)

        if show_hog:
            st.markdown("##### 👁️ What the model actually sees")
            v1, v2 = st.columns(2, gap="large")
            with v1:
                st.image(gray, caption=f"Grayscale {cfg['image_size'][0]}×{cfg['image_size'][1]} input",
                         use_container_width=True, clamp=True)
            with v2:
                st.image(hog_picture(hog_img), caption="HOG edge-orientation map",
                         use_container_width=True, clamp=True)

        st.markdown(
            '<p class="small" style="margin-top:1rem">⚠️ The model only knows cats and dogs: '
            "any other image will still be labelled as one of them.</p>",
            unsafe_allow_html=True,
        )

# ----------------------------------------------------------------------------
# Tab 2 - batch
# ----------------------------------------------------------------------------
with tab_batch:
    st.markdown("#### Classify many images at once")
    files = st.file_uploader(
        "Upload images",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="batch",
    )

    if files and st.button("🚀 Run batch classification", type="primary"):
        rows, thumbs = [], []
        bar = st.progress(0.0, text="Classifying…")
        for i, f in enumerate(files, 1):
            try:
                im = load_image(f)
                lab, pr, _, _, _ = predict(im, model, cfg, class_names)
                rows.append({"file": f.name, "prediction": lab, "confidence": pr[lab],
                             "P(cat)": pr.get("Cat", 0.0), "P(dog)": pr.get("Dog", 0.0)})
                thumbs.append((im, lab, pr[lab]))
            except Exception:
                rows.append({"file": f.name, "prediction": "error", "confidence": 0.0,
                             "P(cat)": 0.0, "P(dog)": 0.0})
            bar.progress(i / len(files), text=f"Classifying… {i}/{len(files)}")
        bar.empty()

        res = pd.DataFrame(rows)
        n_cat = int((res["prediction"] == "Cat").sum())
        n_dog = int((res["prediction"] == "Dog").sum())
        a, b, c = st.columns(3)
        a.markdown(tile(len(res), "Images"), unsafe_allow_html=True)
        b.markdown(tile(f"🐱 {n_cat}", "Cats"), unsafe_allow_html=True)
        c.markdown(tile(f"🐶 {n_dog}", "Dogs"), unsafe_allow_html=True)
        st.write("")

        per_row = 4
        for start in range(0, len(thumbs), per_row):
            cols = st.columns(per_row)
            for col, (im, lab, cf) in zip(cols, thumbs[start:start + per_row]):
                col.image(im, caption=f"{EMOJI[lab]} {lab} · {cf:.0%}", use_container_width=True)

        st.dataframe(
            res,
            use_container_width=True,
            hide_index=True,
            column_config={
                "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                "P(cat)": st.column_config.ProgressColumn("P(cat)", min_value=0, max_value=1, format="%.2f"),
                "P(dog)": st.column_config.ProgressColumn("P(dog)", min_value=0, max_value=1, format="%.2f"),
            },
        )
        st.download_button("⬇️ Download results (CSV)", res.to_csv(index=False).encode("utf-8"),
                           "cat_dog_predictions.csv", "text/csv")

# ----------------------------------------------------------------------------
# Tab 3 - how it works
# ----------------------------------------------------------------------------
with tab_about:
    st.markdown("#### From pixels to prediction")
    s1, s2, s3, s4 = st.columns(4)
    steps = [
        ("1️⃣", "Preprocess", f"Convert to grayscale and resize to {cfg['image_size'][0]}×{cfg['image_size'][1]} pixels."),
        ("2️⃣", "HOG features", f"Describe edge directions ({cfg['orientations']} orientations, "
                               f"{cfg['pixels_per_cell'][0]}×{cfg['pixels_per_cell'][1]} cells) → {model.n_features_in_:,} numbers."),
        ("3️⃣", "Scale", "StandardScaler puts every feature on the same scale"
                        + (" and PCA keeps the most informative directions." if "pca" in model.named_steps else ".")),
        ("4️⃣", "Classify", (f"The {model.named_steps['knn'].n_neighbors} most similar training images vote: cat or dog."
                            if is_knn else f"{clf_text} decides cat or dog and gives a confidence score.")),
    ]
    for col, (icon, title, text) in zip((s1, s2, s3, s4), steps):
        col.markdown(f'<div class="card"><h4>{icon} {title}</h4><p class="small">{text}</p></div>',
                     unsafe_allow_html=True)

    st.write("")
    st.markdown(
        """
        <div class="card">
        <h4>💡 Tips for best results</h4>
        <ul class="small">
            <li>Use a well-lit photo where the animal fills most of the frame.</li>
            <li>One animal per picture works best.</li>
            <li>HOG looks at shapes and edges, so very blurry or heavily filtered images may confuse the model.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<p class="small" style="text-align:center;margin-top:2rem">Made with ❤️ using Streamlit · '
            "Predictions are statistical and can be wrong.</p>", unsafe_allow_html=True)
