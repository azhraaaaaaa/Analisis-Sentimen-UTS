from pathlib import Path
from collections import Counter
import re

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from wordcloud import WordCloud

try:
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    SKLEARN_READY = True
except ImportError:
    SKLEARN_READY = False


# ================================================================
# CAPCUT SENTIMENT STUDIO — PREMIUM DASHBOARD
# ================================================================
st.set_page_config(
    page_title="CapCut Sentiment Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "DataCapcut_3kelas.csv"
MODEL_DIR = ROOT_DIR / "models"
MODEL_PATHS = {
    "Naive Bayes": MODEL_DIR / "naive_bayes.pkl",
    "SVM": MODEL_DIR / "svm.pkl",
    "Logistic Regression": MODEL_DIR / "logistic_regression.pkl",
    "Random Forest": MODEL_DIR / "random_forest.pkl",
}
TFIDF_PATH = MODEL_DIR / "tfidf_all.pkl"
TEST_DATA_PATH = MODEL_DIR / "test_data.csv"

# Cinematic dark palette + luminous creative accents
INK = "#07080D"
SURFACE = "#10121D"
SURFACE_2 = "#171A29"
BORDER = "#2A3046"
TEXT = "#F7F8FF"
MUTED = "#9BA4C2"
LILAC = "#9B7BFF"
CYAN = "#44E9FF"
PINK = "#FF5DCC"
LIME = "#66F6B1"
CORAL = "#FF7183"
AMBER = "#FFC96B"
SLATE = "#AEB6CD"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": BORDER,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": TEXT,
    "grid.color": BORDER,
    "grid.alpha": 0.5,
    "font.family": "DejaVu Sans",
})


# ================================================================
# VISUAL SYSTEM
# ================================================================
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

        html, body, [class*="css"] {{
            font-family: 'DM Sans', sans-serif;
        }}

        .stApp {{
            background:
                radial-gradient(circle at 92% 2%, rgba(155,123,255,.19), transparent 23%),
                radial-gradient(circle at 8% 24%, rgba(68,233,255,.09), transparent 20%),
                radial-gradient(circle at 61% 86%, rgba(255,93,204,.08), transparent 24%),
                {INK};
            color: {TEXT};
        }}

        [data-testid="stHeader"] {{
            background: rgba(7,8,13,.74);
            backdrop-filter: blur(18px);
            border-bottom: 1px solid rgba(42,48,70,.72);
        }}

        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #101526 0%, #0A0C14 100%) !important;
            border-right: 1px solid {BORDER};
        }}

        [data-testid="stSidebar"] > div:first-child {{
            padding-top: .7rem;
        }}

        [data-testid="stSidebar"] .stRadio label {{
            color: {MUTED} !important;
            margin: 3px 0;
            padding: 10px 11px;
            border-radius: 12px;
            font-size: .88rem;
            transition: background .18s ease, color .18s ease, transform .18s ease;
        }}

        [data-testid="stSidebar"] .stRadio label:hover {{
            background: rgba(155,123,255,.13);
            color: {TEXT} !important;
            transform: translateX(2px);
        }}

        .brand-wrap {{
            padding: 16px 4px 25px;
            text-align: center;
        }}

        .brand-orb {{
            width: 60px;
            height: 60px;
            margin: 0 auto 11px;
            position: relative;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 19px;
            color: white;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.45rem;
            font-weight: 700;
            background: linear-gradient(135deg, {LILAC}, {CYAN});
            box-shadow: 0 12px 32px rgba(123,105,255,.36);
            overflow: hidden;
        }}

        .brand-orb::after {{
            content: '';
            position: absolute;
            width: 48px;
            height: 48px;
            top: -25px;
            right: -20px;
            border-radius: 50%;
            background: rgba(255,255,255,.35);
        }}

        .brand-name {{
            color: {TEXT};
            font: 700 1.13rem 'Space Grotesk', sans-serif;
            letter-spacing: -.04em;
        }}

        .brand-subtitle {{
            margin-top: 3px;
            color: {MUTED};
            font-size: .69rem;
            letter-spacing: .04em;
            text-transform: uppercase;
        }}

        .side-foot {{
            margin-top: 22px;
            padding: 15px 0 4px;
            border-top: 1px solid {BORDER};
            color: {MUTED};
            text-align: center;
            font-size: .68rem;
            line-height: 1.6;
        }}

        .hero {{
            position: relative;
            overflow: hidden;
            padding: 31px 34px;
            margin: 6px 0 22px;
            border: 1px solid rgba(155,123,255,.39);
            border-radius: 23px;
            background: linear-gradient(108deg, rgba(155,123,255,.25), rgba(68,233,255,.10) 57%, rgba(255,93,204,.10));
            box-shadow: 0 22px 56px rgba(0,0,0,.19);
        }}

        .hero::before {{
            content: '';
            position: absolute;
            width: 275px;
            height: 275px;
            right: -92px;
            top: -126px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(68,233,255,.27), transparent 66%);
        }}

        .hero::after {{
            content: '';
            position: absolute;
            width: 210px;
            height: 210px;
            left: 56%;
            bottom: -154px;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(255,93,204,.18), transparent 68%);
        }}

        .hero-kicker {{
            position: relative;
            z-index: 1;
            color: {CYAN};
            text-transform: uppercase;
            letter-spacing: .15em;
            font-size: .68rem;
            font-weight: 700;
        }}

        .hero-title {{
            position: relative;
            z-index: 1;
            max-width: 780px;
            margin: 8px 0 0;
            color: {TEXT};
            font: 700 2.08rem/1.1 'Space Grotesk', sans-serif;
            letter-spacing: -.055em;
        }}

        .hero-title span {{
            background: linear-gradient(100deg, {CYAN}, {LILAC}, {PINK});
            -webkit-background-clip: text;
            background-clip: text;
            color: transparent;
        }}

        .hero-desc {{
            position: relative;
            z-index: 1;
            max-width: 690px;
            margin-top: 10px;
            color: {MUTED};
            font-size: .90rem;
            line-height: 1.65;
        }}

        .hero-stats {{
            position: relative;
            z-index: 1;
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-top: 18px;
        }}

        .hero-chip {{
            color: {TEXT};
            background: rgba(10,12,20,.31);
            border: 1px solid rgba(255,255,255,.12);
            border-radius: 999px;
            padding: 6px 10px;
            font-size: .72rem;
            font-weight: 600;
        }}

        .metric-card {{
            position: relative;
            overflow: hidden;
            min-height: 148px;
            padding: 18px;
            border: 1px solid {BORDER};
            border-radius: 18px;
            background: linear-gradient(145deg, rgba(23,26,41,.98), rgba(15,17,29,.97));
            transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease;
        }}

        .metric-card:hover {{
            transform: translateY(-5px);
            border-color: var(--accent);
            box-shadow: 0 15px 28px rgba(0,0,0,.20);
        }}

        .metric-card::after {{
            content: '';
            position: absolute;
            width: 125px;
            height: 125px;
            bottom: -59px;
            right: -45px;
            border-radius: 50%;
            background: radial-gradient(circle, var(--glow), transparent 66%);
        }}

        .metric-icon {{
            width: 34px;
            height: 34px;
            display: flex;
            align-items: center;
            justify-content: center;
            border-radius: 11px;
            color: var(--accent);
            background: var(--soft);
            border: 1px solid var(--stroke);
            font-size: .98rem;
        }}

        .metric-value {{
            position: relative;
            z-index: 1;
            margin-top: 14px;
            color: {TEXT};
            font: 700 1.78rem/1 'Space Grotesk', sans-serif;
            letter-spacing: -.05em;
        }}

        .metric-label {{
            margin-top: 8px;
            color: {MUTED};
            font-size: .67rem;
            font-weight: 700;
            letter-spacing: .10em;
            text-transform: uppercase;
        }}

        .metric-helper {{
            position: relative;
            z-index: 1;
            margin-top: 8px;
            color: var(--accent);
            font-size: .72rem;
            font-weight: 700;
        }}

        .section-title {{
            display: flex;
            align-items: center;
            gap: 11px;
            margin: 30px 0 14px;
            color: {TEXT};
            font: 700 1.04rem 'Space Grotesk', sans-serif;
        }}

        .section-title::after {{
            content: '';
            flex: 1;
            height: 1px;
            background: {BORDER};
        }}

        .panel {{
            height: 100%;
            padding: 18px;
            border: 1px solid {BORDER};
            border-radius: 18px;
            background: linear-gradient(145deg, rgba(23,26,41,.96), rgba(15,17,29,.96));
        }}

        .panel-label {{
            color: {MUTED};
            font-size: .67rem;
            font-weight: 700;
            letter-spacing: .09em;
            text-transform: uppercase;
        }}

        .panel-title {{
            margin-top: 5px;
            color: {TEXT};
            font-size: .98rem;
            font-weight: 700;
        }}

        .panel-text {{
            margin-top: 5px;
            color: {MUTED};
            font-size: .80rem;
            line-height: 1.56;
        }}

        .pulse-wrap {{
            margin: 17px 0 4px;
        }}

        .pulse-track {{
            height: 13px;
            display: flex;
            overflow: hidden;
            background: #0B0E17;
            border: 1px solid {BORDER};
            border-radius: 999px;
        }}

        .pulse-positive {{ background: linear-gradient(90deg, {LIME}, {CYAN}); }}
        .pulse-neutral {{ background: linear-gradient(90deg, {AMBER}, #FFE9A7); }}
        .pulse-negative {{ background: linear-gradient(90deg, {CORAL}, {PINK}); }}

        .legend-row {{
            display: flex;
            justify-content: space-between;
            margin-top: 10px;
            color: {MUTED};
            font-size: .73rem;
        }}

        .legend-row strong {{ color: {TEXT}; }}

        .insight {{
            position: relative;
            overflow: hidden;
            padding: 15px 16px;
            margin-bottom: 11px;
            border: 1px solid {BORDER};
            border-left: 3px solid var(--accent, {LILAC});
            border-radius: 13px;
            background: linear-gradient(145deg, rgba(23,26,41,.95), rgba(15,17,29,.96));
            color: {MUTED};
            font-size: .83rem;
            line-height: 1.56;
        }}

        .insight strong {{
            display: block;
            margin-bottom: 3px;
            color: {TEXT};
            font-size: .87rem;
        }}

        .tag {{
            display: inline-block;
            margin: 2px 4px 2px 0;
            padding: 4px 10px;
            border: 1px solid var(--tag-border, rgba(68,233,255,.30));
            border-radius: 999px;
            color: var(--tag-color, {CYAN});
            background: var(--tag-bg, rgba(68,233,255,.08));
            font-size: .70rem;
            font-weight: 700;
        }}

        .result-card, .empty-card {{
            min-height: 310px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 28px;
            text-align: center;
            border-radius: 19px;
            background: linear-gradient(145deg, rgba(23,26,41,.96), rgba(15,17,29,.97));
            border: 1px solid {BORDER};
        }}

        .empty-card {{
            background: rgba(16,18,29,.64);
            border-style: dashed;
        }}

        .result-icon {{
            width: 75px;
            height: 75px;
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 14px;
            color: var(--result-color, {LILAC});
            background: var(--result-bg, rgba(155,123,255,.12));
            border: 1px solid var(--result-border, rgba(155,123,255,.36));
            border-radius: 22px;
            font-size: 1.9rem;
        }}

        .result-title {{
            color: {TEXT};
            font: 700 1.36rem 'Space Grotesk', sans-serif;
        }}

        .result-text {{
            max-width: 320px;
            margin-top: 8px;
            color: {MUTED};
            font-size: .84rem;
            line-height: 1.56;
        }}

        .about-card {{
            min-height: 194px;
            padding: 21px;
            border: 1px solid {BORDER};
            border-radius: 18px;
            background: linear-gradient(145deg, rgba(23,26,41,.98), rgba(15,17,29,.96));
        }}

        .about-card h3 {{
            margin: 0 0 10px;
            color: {CYAN};
            font-size: .69rem;
            letter-spacing: .11em;
            text-transform: uppercase;
        }}

        .about-card p, .about-card li {{
            color: {MUTED};
            font-size: .85rem;
            line-height: 1.64;
        }}

        .about-card ul {{ margin: 0; padding-left: 17px; }}

        .stTextArea textarea, .stTextInput input {{
            color: {TEXT} !important;
            background: #0D1020 !important;
            border: 1px solid {BORDER} !important;
            border-radius: 12px !important;
        }}

        .stTextArea textarea:focus, .stTextInput input:focus {{
            border-color: {LILAC} !important;
            box-shadow: 0 0 0 2px rgba(155,123,255,.14) !important;
        }}

        .stSelectbox > div > div {{
            background: #0D1020 !important;
            border-radius: 12px !important;
        }}

        .stButton > button {{
            border: none !important;
            border-radius: 11px !important;
            padding: .64rem 1rem !important;
            color: white !important;
            background: linear-gradient(135deg, {LILAC}, #5F93FF 56%, {CYAN}) !important;
            box-shadow: 0 9px 22px rgba(116,94,255,.25);
            font-size: .84rem !important;
            font-weight: 700 !important;
            transition: transform .16s ease, box-shadow .16s ease !important;
        }}

        .stButton > button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 14px 28px rgba(116,94,255,.35);
        }}

        .stDownloadButton > button {{
            background: rgba(68,233,255,.08) !important;
            border: 1px solid rgba(68,233,255,.35) !important;
            border-radius: 11px !important;
            color: {CYAN} !important;
            font-weight: 700 !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{ gap: 8px; border-bottom: 1px solid {BORDER}; }}
        .stTabs [data-baseweb="tab"] {{ color: {MUTED}; border-radius: 10px 10px 0 0; padding: 8px 13px; font-size: .82rem; }}
        .stTabs [aria-selected="true"] {{ color: {TEXT} !important; background: rgba(155,123,255,.13); }}

        [data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 14px; overflow: hidden; }}
        .stProgress > div > div > div {{ background: linear-gradient(90deg, {LILAC}, {CYAN}) !important; }}

        @media (max-width: 760px) {{
            .hero {{ padding: 25px 20px; }}
            .hero-title {{ font-size: 1.62rem; }}
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ================================================================
# DATA / MODEL LAYER
# ================================================================
@st.cache_data(show_spinner=False)
def load_data(path: str) -> pd.DataFrame:
    """Load the CapCut review CSV and create dashboard-ready columns."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            "DataCapcut.csv tidak ditemukan. Pastikan file berada di folder data."
        )

    data = pd.read_csv(file_path)
    data.columns = [str(col).strip() for col in data.columns]
    required = {"userName", "score", "content"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(
            "Kolom dataset belum lengkap. Kolom yang diperlukan: userName, score, content. "
            f"Kolom tidak ditemukan: {', '.join(sorted(missing))}"
        )

    data = data.copy()
    data["score"] = pd.to_numeric(data["score"], errors="coerce")
    data["content"] = data["content"].fillna("").astype(str).str.strip()
    data["userName"] = data["userName"].fillna("Pengguna Anonim").astype(str).str.strip()
    data = data.dropna(subset=["score"])
    data = data[data["content"].str.len() > 0].reset_index(drop=True)
    data["score"] = data["score"].clip(1, 5).astype(int)

    # 4–5 = positif, 3 = netral, 1–2 = negatif.
    data["sentiment"] = np.select(
        [data["score"] >= 4, data["score"] == 3, data["score"] <= 2],
        [1, 2, 0],
        default=2,
    ).astype(int)
    data["sentiment_label"] = data["sentiment"].map(
        {1: "Positif", 2: "Netral", 0: "Negatif"}
    )
    data["rating_label"] = data["score"].map(lambda score: f"{score} / 5")
    return data


@st.cache_resource(show_spinner=False)
def load_model(model_path: str, tfidf_path: str):
    """Model stays optional so dashboard pages remain usable without it."""
    try:
        model_file = Path(model_path)
        tfidf_file = Path(tfidf_path)
        if not (model_file.exists() and tfidf_file.exists()):
            return None, None, "File model atau TF-IDF belum ditemukan."
        model = joblib.load(model_file)
        tfidf = joblib.load(tfidf_file)
        return model, tfidf, None
    except Exception as error:
        return None, None, f"Model belum dapat dimuat: {error}"


@st.cache_data(show_spinner=False)
def top_words(text: str, limit: int = 12):
    stopwords = {
        "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "saya", "aku",
        "nya", "dalam", "pada", "ada", "tidak", "ga", "gak", "banget", "sangat", "lebih",
        "juga", "sudah", "bisa", "masih", "karena", "sebagai", "atau", "jadi", "kalo", "kalau",
        "oleh", "dengan", "the", "dan", "aplikasi", "capcut", "app", "apk", "nya", "aja",
    }
    words = re.findall(r"[a-zA-ZÀ-ÿ]{3,}", text.lower())
    words = [word for word in words if word not in stopwords]
    return Counter(words).most_common(limit)


@st.cache_data(show_spinner=False)

@st.cache_data(show_spinner=False)
def evaluate_model(content: tuple, labels: tuple, model_path: str, tfidf_path: str):
    """Evaluasi model pada tiga kelas sentimen."""
    if not SKLEARN_READY:
        return None, "scikit-learn belum terpasang."

    try:
        model = joblib.load(model_path)
        tfidf = joblib.load(tfidf_path)

        matrix = tfidf.transform(list(content))
        predicted = model.predict(matrix)

        class_labels = ["Negatif", "Netral", "Positif"]
        actual = np.asarray(labels)
        predicted = np.asarray(predicted)

        cm = confusion_matrix(
            actual, predicted, labels=class_labels
        )

        precision, recall, f1, support = precision_recall_fscore_support(
            actual,
            predicted,
            labels=class_labels,
            zero_division=0
        )

        return {
            "accuracy": accuracy_score(actual, predicted),
            "cm": cm,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }, None

    except Exception as error:
        return None, f"Evaluasi tidak dapat diproses: {error}"



def make_wordcloud(text: str, colormap: str):
    if not text.strip():
        return None
    return WordCloud(
        width=1200,
        height=480,
        background_color=SURFACE,
        colormap=colormap,
        max_words=140,
        prefer_horizontal=0.88,
        collocations=False,
        margin=7,
    ).generate(text)


def metric_card(icon: str, value: str, label: str, helper: str, accent: str, soft: str, stroke: str, glow: str):
    st.markdown(
        f"""
        <div class="metric-card" style="--accent:{accent}; --soft:{soft}; --stroke:{stroke}; --glow:{glow};">
            <div class="metric-icon">{icon}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
            <div class="metric-helper">{helper}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)


def hero(kicker: str, title: str, description: str, chips: list[str]):
    chip_html = "".join(f'<span class="hero-chip">{chip}</span>' for chip in chips)
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-desc">{description}</div>
            <div class="hero-stats">{chip_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def sentiment_color(label: str) -> str:
    return {"Positif": LIME, "Netral": AMBER, "Negatif": CORAL}.get(label, SLATE)


# ================================================================
# APP INITIALIZATION
# ================================================================
try:
    df = load_data(str(DATA_PATH))
except Exception as exc:
    st.error(f"Tidak dapat membaca dataset: {exc}")
    st.stop()

# Muat seluruh model yang sudah dilatih
loaded_models = {}
model_errors = {}
for model_name, model_path in MODEL_PATHS.items():
    loaded_model, loaded_tfidf, load_error = load_model(str(model_path), str(TFIDF_PATH))
    if loaded_model is not None and loaded_tfidf is not None:
        loaded_models[model_name] = loaded_model
    else:
        model_errors[model_name] = load_error

# Model default untuk status sistem dan kompatibilitas bagian dashboard lama
model = loaded_models.get("Naive Bayes")
tfidf = joblib.load(TFIDF_PATH) if TFIDF_PATH.exists() else None
model_error = None if loaded_models else "Tidak ada model yang berhasil dimuat."

# Data testing yang sama dengan proses training
try:
    test_df = pd.read_csv(TEST_DATA_PATH) if TEST_DATA_PATH.exists() else pd.DataFrame()
except Exception:
    test_df = pd.DataFrame()

counts = df["sentiment_label"].value_counts().reindex(["Positif", "Netral", "Negatif"], fill_value=0)
total = int(len(df))
positive = int(counts["Positif"])
neutral = int(counts["Netral"])
negative = int(counts["Negatif"])
avg_score = float(df["score"].mean()) if total else 0.0
positive_pct = positive / total * 100 if total else 0.0
negative_pct = negative / total * 100 if total else 0.0
neutral_pct = neutral / total * 100 if total else 0.0


# ================================================================
# SIDEBAR
# ================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-wrap">
            <div class="brand-orb">✦</div>
            <div class="brand-name">CapCut Studio</div>
            <div class="brand-subtitle">Sentiment Intelligence</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    menu = st.radio(
        "Navigasi",
        [
            "◈  Dashboard",
            "☁  WordCloud",
            "◉  Evaluasi Model",
            "✦  Prediksi",
            "▤  Dataset",
            "◌  Tentang",
        ],
        label_visibility="collapsed",
    )

    model_status = "Model siap" if model is not None else "Model belum aktif"
    st.markdown(
        f"""
        <div class="side-foot">
            <div style="color:{CYAN}; font-weight:700;">{model_status}</div>
            TF-IDF · 4 Model ML · Google Play Reviews<br>
            CapCut Sentiment Studio
        </div>
        """,
        unsafe_allow_html=True,
    )


# ================================================================
# PAGE: DASHBOARD
# ================================================================
if "Dashboard" in menu:
    hero(
        "Creative feedback, decoded",
        "Dengarkan suara kreator melalui <span>sentimen CapCut</span>.",
        "Dashboard ini merangkum pola ulasan pengguna CapCut dari Google Play Store agar isu utama dan pengalaman positif lebih cepat terlihat.",
        [
            f"✦ {total:,} ulasan terbaca",
            f"★ rating rata-rata {avg_score:.2f}/5",
            f"↗ {positive_pct:.1f}% positif",
        ],
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("▤", f"{total:,}", "Total Ulasan", "Dataset aktif", CYAN, "rgba(68,233,255,.10)", "rgba(68,233,255,.28)", "rgba(68,233,255,.33)")
    with c2:
        metric_card("★", f"{avg_score:.2f}", "Rating Rata-Rata", "dari skala 5", AMBER, "rgba(255,201,107,.10)", "rgba(255,201,107,.28)", "rgba(255,201,107,.32)")
    with c3:
        metric_card("↗", f"{positive_pct:.1f}%", "Sentimen Positif", f"{positive:,} ulasan", LIME, "rgba(102,246,177,.10)", "rgba(102,246,177,.28)", "rgba(102,246,177,.32)")
    with c4:
        metric_card("↘", f"{negative_pct:.1f}%", "Sentimen Negatif", f"{negative:,} ulasan", CORAL, "rgba(255,113,131,.10)", "rgba(255,113,131,.28)", "rgba(255,113,131,.32)")

    section("Sentiment Pulse")
    left, right = st.columns([1.5, 1], gap="large")

    with left:
        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-label">Distribusi keseluruhan</div>
                <div class="panel-title">Bagaimana suasana ulasan CapCut hari ini?</div>
                <div class="panel-text">Label dibentuk dari rating pengguna: 4–5 positif, 3 netral, dan 1–2 negatif.</div>
                <div class="pulse-wrap">
                    <div class="pulse-track">
                        <div class="pulse-positive" style="width:{positive_pct:.2f}%"></div>
                        <div class="pulse-neutral" style="width:{neutral_pct:.2f}%"></div>
                        <div class="pulse-negative" style="width:{negative_pct:.2f}%"></div>
                    </div>
                </div>
                <div class="legend-row"><span>Positif <strong>{positive_pct:.1f}%</strong></span><span>Netral <strong>{neutral_pct:.1f}%</strong></span><span>Negatif <strong>{negative_pct:.1f}%</strong></span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        rating_counts = df["score"].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
        fig, ax = plt.subplots(figsize=(8.4, 3.9))
        bars = ax.bar(
            ["1★", "2★", "3★", "4★", "5★"],
            rating_counts.values,
            width=.58,
            color=[CORAL, "#FF9B78", AMBER, "#80E7D0", CYAN],
            edgecolor="none",
            zorder=3,
        )
        ax.set_title("Distribusi Rating Pengguna", loc="left", fontsize=11, fontweight="bold", pad=14)
        ax.set_ylabel("Jumlah ulasan", fontsize=8)
        ax.yaxis.grid(True, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=8)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rating_counts.max() * .02, 1), f"{int(bar.get_height()):,}", ha="center", va="bottom", fontsize=8, color=TEXT, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)

    with right:
        dominant = counts.idxmax()
        dominant_count = int(counts.max())
        top_positive = " ".join(df.loc[df["sentiment"] == 1, "content"].tolist())
        key_words = top_words(top_positive, 8)
        keywords_html = "".join(
            f'<span class="tag" style="--tag-color:{CYAN}; --tag-bg:rgba(68,233,255,.08); --tag-border:rgba(68,233,255,.28);">{word}</span>'
            for word, _ in key_words
        ) or '<span class="tag">Belum ada kata dominan</span>'
        st.markdown(
            f"""
            <div class="insight" style="--accent:{LILAC};">
                <strong>◈ Dominan: {dominant}</strong>
                Sentimen {dominant.lower()} mendominasi dengan {dominant_count:,} ulasan dari keseluruhan dataset.
            </div>
            <div class="insight" style="--accent:{CYAN};">
                <strong>✦ Kata yang sering muncul pada ulasan positif</strong>
                {keywords_html}
            </div>
            <div class="insight" style="--accent:{CORAL};">
                <strong>◉ Area perhatian</strong>
                Ada {negative:,} ulasan negatif yang dapat ditelusuri pada halaman Dataset untuk menemukan keluhan pengguna secara spesifik.
            </div>
            """,
            unsafe_allow_html=True,
        )

    section("Sentimen dalam Fokus")
    chart_col, text_col = st.columns([1.1, .9], gap="large")
    with chart_col:
        fig, ax = plt.subplots(figsize=(7.2, 4.0))
        values = [positive, neutral, negative]
        wedges, _, autotexts = ax.pie(
            values,
            colors=[LIME, AMBER, CORAL],
            startangle=92,
            autopct=lambda p: f"{p:.1f}%" if p > 4 else "",
            pctdistance=.75,
            wedgeprops=dict(width=.47, edgecolor=SURFACE, linewidth=4),
        )
        for text in autotexts:
            text.set_color(TEXT)
            text.set_fontsize(9)
            text.set_fontweight("bold")
        ax.text(0, .08, "VOICE", ha="center", va="center", color=MUTED, fontsize=8, fontweight="bold")
        ax.text(0, -.11, "OF USERS", ha="center", va="center", color=TEXT, fontsize=11, fontweight="bold")
        ax.set_title("Komposisi Sentimen", loc="left", fontsize=11, fontweight="bold", pad=13)
        ax.legend(["Positif", "Netral", "Negatif"], loc="lower center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False, fontsize=8, labelcolor=MUTED)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
    with text_col:
        st.markdown(
            f"""
            <div class="panel">
                <div class="panel-label">Ringkasan otomatis</div>
                <div class="panel-title">Apa yang perlu dibaca dari data ini?</div>
                <div class="panel-text" style="margin-top:12px;">
                    <b style="color:{LIME};">Positif:</b> {positive_pct:.1f}% ulasan menandakan pengalaman pengguna yang baik.<br><br>
                    <b style="color:{AMBER};">Netral:</b> {neutral_pct:.1f}% ulasan berada di tengah dan berpotensi menjadi peluang perbaikan.<br><br>
                    <b style="color:{CORAL};">Negatif:</b> {negative_pct:.1f}% ulasan perlu dianalisis dengan pencarian kata kunci, terutama pada tema fitur, pembayaran, ekspor, atau performa aplikasi.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ================================================================
# PAGE: WORD CLOUD
# ================================================================
elif "WordCloud" in menu:
    hero(
        "Language map",
        "Kata yang membentuk <span>pengalaman pengguna</span>.",
        "Word Cloud menampilkan istilah paling sering muncul dalam ulasan CapCut. Gunakan halaman ini untuk membaca tema percakapan dengan cepat.",
        ["☁ visualisasi kata", "✦ ulasan positif", "◉ ulasan negatif"],
    )

    tabs = st.tabs(["✦ Positif", "◌ Netral", "◉ Negatif"])
    tab_config = [
        (tabs[0], 1, "winter", "Positif", LIME),
        (tabs[1], 2, "Wistia", "Netral", AMBER),
        (tabs[2], 0, "magma", "Negatif", CORAL),
    ]

    for tab, label_id, cmap, label, accent in tab_config:
        with tab:
            text = " ".join(df.loc[df["sentiment"] == label_id, "content"].tolist())
            cloud = make_wordcloud(text, cmap)
            if cloud is None:
                st.info("Belum ada ulasan yang dapat divisualisasikan pada kategori ini.")
                continue
            fig, ax = plt.subplots(figsize=(12, 4.8))
            ax.imshow(cloud, interpolation="bilinear")
            ax.axis("off")
            fig.patch.set_facecolor(SURFACE)
            fig.tight_layout(pad=0)
            st.pyplot(fig, use_container_width=True)

            keywords = top_words(text, 12)
            keyword_df = pd.DataFrame(keywords, columns=["Kata", "Frekuensi"])
            col_word, col_chart = st.columns([.82, 1.18], gap="large")
            with col_word:
                tags = "".join(
                    f'<span class="tag" style="--tag-color:{accent}; --tag-bg:rgba(255,255,255,.04); --tag-border:{accent}55;">{word} · {freq}</span>'
                    for word, freq in keywords
                )
                st.markdown(
                    f"""
                    <div class="panel">
                        <div class="panel-label">Topik {label.lower()}</div>
                        <div class="panel-title">Kata paling sering muncul</div>
                        <div class="panel-text" style="margin-top:12px;">{tags or 'Tidak ada kata yang cukup sering muncul.'}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with col_chart:
                if not keyword_df.empty:
                    fig2, ax2 = plt.subplots(figsize=(6.7, 3.5))
                    shown = keyword_df.iloc[::-1]
                    ax2.barh(shown["Kata"], shown["Frekuensi"], color=accent, edgecolor="none")
                    ax2.set_title(f"Top 12 kata — {label}", loc="left", fontsize=10, fontweight="bold", pad=12)
                    ax2.xaxis.grid(True)
                    ax2.set_axisbelow(True)
                    ax2.spines[["top", "right", "bottom"]].set_visible(False)
                    ax2.tick_params(labelsize=8)
                    fig2.tight_layout()
                    st.pyplot(fig2, use_container_width=True)



# ================================================================
# PAGE: EVALUASI MODEL
# ================================================================

elif "Evaluasi" in menu:

    hero(
        "Model performance",
        "Perbandingan <span>empat model klasifikasi</span>.",
        "Evaluasi akhir menggunakan data testing untuk mengukur performa setiap algoritma.",
        ["◉ Data Testing", "✦ TF-IDF", "▤ 4 Algoritma"],
    )

    # Lokasi file hasil evaluasi
    RESULT_PATH = MODEL_DIR / "hasil_evaluasi_testing.csv"
    VISUAL_DIR = MODEL_DIR / "visualisasi"

    if not RESULT_PATH.exists():

        st.warning(
            "File hasil evaluasi belum ditemukan. "
            "Jalankan train_models.py terlebih dahulu."
        )

    else:

        results_df = pd.read_csv(RESULT_PATH)

        # Tabel perbandingan
        section("Perbandingan Performa Empat Model")

        display_df = results_df.copy()

        metric_columns = [
            "Accuracy",
            "Precision_Macro",
            "Recall_Macro",
            "F1_Macro",
            "F1_Weighted"
        ]

        for col in metric_columns:
            display_df[col] = display_df[col] * 100

        display_df = display_df.rename(columns={
            "Precision_Macro": "Precision Macro",
            "Recall_Macro": "Recall Macro",
            "F1_Macro": "F1 Macro",
            "F1_Weighted": "F1 Weighted",
            "ROC_AUC": "ROC-AUC"
        })

        st.dataframe(
            display_df.round(2),
            use_container_width=True,
            hide_index=True
        )

        # Model terbaik berdasarkan F1 Macro
        best_model = results_df.sort_values(
            "F1_Macro",
            ascending=False
        ).iloc[0]

        st.success(
            f"Model terbaik berdasarkan F1 Macro: "
            f"{best_model['Model']} "
            f"({best_model['F1_Macro'] * 100:.2f}%)"
        )

        # Grafik perbandingan
        section("Grafik Perbandingan Model")

        chart_df = results_df.set_index("Model")[
            ["Accuracy", "F1_Macro", "F1_Weighted"]
        ] * 100

        chart_df = chart_df.rename(columns={
            "F1_Macro": "F1 Macro",
            "F1_Weighted": "F1 Weighted"
        })

        st.bar_chart(
            chart_df,
            use_container_width=True
        )

        # Pilihan model untuk confusion matrix
        section("Confusion Matrix")

        selected_model = st.selectbox(
            "Pilih model:",
            results_df["Model"].tolist()
        )

        filename = selected_model.lower().replace(" ", "_")

        cm_path = (
            VISUAL_DIR /
            f"confusion_matrix_{filename}.png"
        )

        if cm_path.exists():
            st.image(
                str(cm_path),
                caption=f"Confusion Matrix - {selected_model}",
                use_container_width=True
            )
        else:
            st.warning("Gambar Confusion Matrix belum ditemukan.")

        # ROC Curve
        section("ROC Curve - Perbandingan Empat Model")

        roc_path = VISUAL_DIR / "roc_curve_perbandingan.png"

        if roc_path.exists():
            st.image(
                str(roc_path),
                caption="ROC Curve empat model menggunakan data testing",
                use_container_width=True
            )
        else:
            st.warning("Gambar ROC Curve belum ditemukan.")

        # Penjelasan evaluasi
        section("Interpretasi Hasil")

        st.markdown(
            """
            Evaluasi dilakukan menggunakan data testing yang sama
            untuk seluruh algoritma. Nilai Accuracy menunjukkan
            ketepatan prediksi secara keseluruhan, sedangkan
            Precision, Recall, dan F1-Score digunakan untuk
            menilai kemampuan model dalam mengenali setiap kelas
            sentimen.

            ROC-AUC digunakan untuk melihat kemampuan model
            membedakan kelas sentimen. Semakin mendekati nilai 1,
            semakin baik kemampuan pemisahan kelas model.
            """
        )

        # Download hasil evaluasi
        st.download_button(
            "Download Hasil Evaluasi (.csv)",
            data=results_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="hasil_evaluasi_testing.csv",
            mime="text/csv"
        )
        
# ================================================================
# PAGE: PREDICTION
# ================================================================

elif "Prediksi" in menu:
    hero(
        "Text to insight",
        "Kenali <span>sentimen ulasan CapCut</span>.",
        "Pilih algoritma, lalu masukkan ulasan untuk mengetahui sentimennya.",
        ["✦ TF-IDF", "◉ 4 algoritma", "↗ 3 kelas sentimen"],
    )

    if not loaded_models:
        st.warning(model_error or "Model belum tersedia.")
        st.stop()

    selected_prediction_model = st.selectbox(
        "Pilih model klasifikasi",
        list(loaded_models.keys()),
        key="prediction_model",
    )
    selected_model = loaded_models[selected_prediction_model]

    def set_prediction_text(value: str):
        st.session_state["prediction_text"] = value

    input_col, result_col = st.columns([1, 1], gap="large")

    with input_col:
        st.markdown(
            '<div class="panel-label">Contoh cepat</div>',
            unsafe_allow_html=True
        )

        quick_examples = [
            ("✦ Positif", "Aplikasi CapCut sangat bagus dan mudah digunakan."),
            ("◉ Negatif", "Aplikasi sering error dan gagal menyimpan video."),
            ("◇ Netral", "Aplikasi ini memiliki fitur edit video."),
        ]

        ex1, ex2, ex3 = st.columns(3)

        for holder, (label, example_text) in zip(
            [ex1, ex2, ex3], quick_examples
        ):
            with holder:
                st.button(
                    label,
                    key=f"ex_{label}",
                    on_click=set_prediction_text,
                    args=(example_text,),
                    use_container_width=True,
                )

        review = st.text_area(
            "Tulis ulasan CapCut",
            key="prediction_text",
            placeholder="Masukkan ulasan di sini...",
            height=190,
        )

        predict_button = st.button(
            "Analisis Sentimen ✦",
            use_container_width=True
        )

    with result_col:
        if predict_button and review.strip():
            try:
                vector = tfidf.transform([review])
                prediction = str(selected_model.predict(vector)[0])

                probabilities = selected_model.predict_proba(vector)[0]
                model_classes = list(selected_model.classes_)

                probability_map = {
                    str(label): float(prob)
                    for label, prob in zip(model_classes, probabilities)
                }

                labels = ["Negatif", "Netral", "Positif"]
                colors = [CORAL, AMBER, LIME]

                result_color = sentiment_color(prediction)
                result_message = {
                    "Negatif": "Ulasan menunjukkan pengalaman yang kurang baik.",
                    "Netral": "Ulasan menunjukkan tanggapan yang cenderung netral.",
                    "Positif": "Ulasan menunjukkan pengalaman yang baik.",
                }.get(prediction, "Sentimen berhasil diprediksi.")

                confidence = probability_map.get(prediction, 0) * 100

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-icon"
                             style="--result-color:{result_color};">
                            ✦
                        </div>
                        <div class="result-title"
                             style="color:{result_color};">
                            Sentimen {prediction}
                        </div>
                        <div class="result-text">
                            {result_message}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.caption(f"Model yang digunakan: {selected_prediction_model}")
                st.markdown(
                    f"**Tingkat keyakinan model: {confidence:.1f}%**"
                )
                st.progress(confidence / 100)

                fig, ax = plt.subplots(figsize=(6, 2.5))

                values = [
                    probability_map.get(label, 0) * 100
                    for label in labels
                ]

                ax.barh(labels, values, color=colors)
                ax.set_xlim(0, 100)
                ax.set_xlabel("Probabilitas (%)")
                ax.set_title("Probabilitas Setiap Sentimen")
                fig.tight_layout()

                st.pyplot(fig, use_container_width=True)

            except Exception as error:
                st.error(f"Prediksi gagal: {error}")

        elif predict_button:
            st.warning("Masukkan ulasan terlebih dahulu.")

        else:
            st.info("Masukkan ulasan untuk memulai prediksi.")


# ================================================================
# PAGE: DATASET
# ================================================================
elif "Dataset" in menu:
    hero(
        "Explore the voice",
        "Telusuri setiap ulasan, bukan hanya <span>angka ringkas</span>.",
        "Gunakan filter untuk menemukan ulasan berdasarkan sentimen, rating, atau kata tertentu. Ini membantu menghubungkan metrik dengan masukan pengguna yang nyata.",
        [f"▤ {total:,} data", "✦ filter interaktif", "↘ export CSV"],
    )

    f1, f2, f3, f4 = st.columns([1.7, 1, 1, .8])
    with f1:
        search = st.text_input("Cari isi ulasan", placeholder="Misal: error, premium, ekspor, bagus...")
    with f2:
        selected_sentiment = st.selectbox("Sentimen", ["Semua", "Positif", "Netral", "Negatif"])
    with f3:
        selected_score = st.selectbox("Rating", ["Semua", "1", "2", "3", "4", "5"])
    with f4:
        row_limit = st.selectbox("Baris", [50, 100, 200, 500, "Semua"], index=1)

    filtered = df.copy()
    if selected_sentiment != "Semua":
        filtered = filtered[filtered["sentiment_label"] == selected_sentiment]
    if selected_score != "Semua":
        filtered = filtered[filtered["score"] == int(selected_score)]
    if search.strip():
        filtered = filtered[filtered["content"].str.contains(search.strip(), case=False, na=False)]

    display_df = filtered[["userName", "score", "sentiment_label", "content"]].rename(columns={
        "userName": "Pengguna",
        "score": "Rating",
        "sentiment_label": "Sentimen",
        "content": "Ulasan",
    })
    if row_limit != "Semua":
        display_df = display_df.head(int(row_limit))

    st.markdown(
        f'<div class="panel-text" style="margin:17px 0 10px;">Menampilkan <b style="color:{TEXT};">{len(display_df):,}</b> dari <b style="color:{TEXT};">{len(filtered):,}</b> data yang sesuai.</div>',
        unsafe_allow_html=True,
    )
    st.dataframe(display_df.reset_index(drop=True), use_container_width=True, height=500, hide_index=True)

    csv = filtered.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Download hasil filter (.csv)",
        data=csv,
        file_name="capcut_sentiment_filtered.csv",
        mime="text/csv",
    )


# ================================================================
# PAGE: ABOUT
# ================================================================
elif "Tentang" in menu:
    hero(
        "Behind the dashboard",
        "Dari ulasan mentah menjadi <span>insight yang terarah</span>.",
        "CapCut Sentiment Studio dirancang sebagai dashboard analisis sentimen untuk membantu memahami pengalaman pengguna aplikasi CapCut berdasarkan ulasan Google Play Store.",
        ["✦ Streamlit", "◉ Naive Bayes", "▤ TF-IDF"],
    )

    a1, a2 = st.columns(2, gap="large")
    with a1:
        st.markdown(
            f"""
            <div class="about-card">
                <h3>Tujuan Analisis</h3>
                <p>Mengklasifikasikan dan memvisualisasikan sentimen pengguna CapCut untuk mengidentifikasi persepsi positif, netral, dan negatif terhadap pengalaman penggunaan aplikasi.</p>
                <span class="tag" style="--tag-color:{CYAN}; --tag-bg:rgba(68,233,255,.08);">Ulasan pengguna</span>
                <span class="tag" style="--tag-color:{LILAC}; --tag-bg:rgba(155,123,255,.08);">Insight produk</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            f"""
            <div class="about-card">
                <h3>Dataset Aktif</h3>
                <ul>
                    <li>Sumber data: Google Play Store</li>
                    <li>Total ulasan siap analisis: <b style="color:{TEXT};">{total:,}</b></li>
                    <li>Rata-rata rating: <b style="color:{AMBER};">{avg_score:.2f}/5</b></li>
                    <li>Skema label: 4–5 positif, 3 netral, 1–2 negatif</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b1, b2 = st.columns(2, gap="large")
    with b1:
        st.markdown(
            f"""
            <div class="about-card">
                <h3>Pipeline NLP</h3>
                <ul>
                    <li>Input ulasan pengguna</li>
                    <li>Representasi teks dengan <b style="color:{TEXT};">TF-IDF</b></li>
                    <li>Klasifikasi menggunakan <b style="color:{TEXT};">Naive Bayes, SVM, Logistic Regression, dan Random Forest</b></li>
                    <li>Visualisasi distribusi, Word Cloud, serta tabel eksplorasi</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b2:
        status = f"{len(loaded_models)} model siap dipakai" if loaded_models else "Perlu memuat ulang file model"
        color = LIME if model is not None else CORAL
        st.markdown(
            f"""
            <div class="about-card">
                <h3>Status Sistem</h3>
                <p><b style="color:{color};">{status}</b></p>
                <p>Halaman Dashboard, WordCloud, Dataset, dan Tentang bekerja langsung dari file <b style="color:{TEXT};">DataCapcut.csv</b>. Halaman Prediksi serta Evaluasi memerlukan model dan TF-IDF yang kompatibel dengan data CapCut.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="panel" style="margin-top:22px; text-align:center;">
            <div class="panel-label">CapCut Sentiment Studio</div>
            <div class="panel-text">Built for clear analysis, vivid storytelling, and better product insight.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
