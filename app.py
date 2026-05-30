import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import zipfile
import io
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="EduKNN · Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS – dark academic, teal accents
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Main background */
.stApp {
    background: #0f1117;
    color: #e8eaf0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b27 !important;
    border-right: 1px solid #1e2a3a;
}
[data-testid="stSidebar"] * { color: #c9d1de !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stRadio label { color: #8fa3bf !important; font-size: 0.78rem; letter-spacing: 0.06em; text-transform: uppercase; }

/* Header */
.edu-header {
    background: linear-gradient(135deg, #0d2137 0%, #0b3d52 60%, #083a4a 100%);
    border-radius: 16px;
    padding: 2.2rem 2.8rem;
    margin-bottom: 2rem;
    border: 1px solid #1a4a60;
    box-shadow: 0 8px 32px rgba(0,0,0,0.4);
    position: relative;
    overflow: hidden;
}
.edu-header::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(0,210,190,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.edu-header h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.4rem;
    color: #e0f4f8;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.02em;
}
.edu-header p {
    color: #7fb8cc;
    font-size: 1rem;
    margin: 0;
    font-weight: 300;
}
.accent { color: #00d2be; }

/* Metric cards */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.metric-card {
    background: #161b27;
    border: 1px solid #1e2a3a;
    border-radius: 12px;
    padding: 1.2rem 1.6rem;
    flex: 1; min-width: 140px;
    position: relative;
    overflow: hidden;
}
.metric-card::after {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, #00d2be, #0066cc);
    border-radius: 3px 0 0 3px;
}
.metric-val {
    font-family: 'DM Serif Display', serif;
    font-size: 2rem;
    color: #00d2be;
    line-height: 1;
}
.metric-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #5a7a93;
    margin-top: 4px;
}

/* Section headers */
.section-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.3rem;
    color: #c9e8f0;
    border-bottom: 1px solid #1e2a3a;
    padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem 0;
}

/* Prediction badge */
.pred-badge {
    display: inline-block;
    padding: 0.5rem 1.6rem;
    border-radius: 40px;
    font-family: 'DM Serif Display', serif;
    font-size: 1.6rem;
    letter-spacing: 0.05em;
    font-weight: 700;
    margin: 0.8rem 0;
}
.pred-H { background: linear-gradient(135deg,#003d2e,#004d38); color: #00e5a0; border: 1px solid #00c47a; }
.pred-M { background: linear-gradient(135deg,#2d2d00,#3d3a00); color: #ffe066; border: 1px solid #d4b800; }
.pred-L { background: linear-gradient(135deg,#3d0a0a,#4d1010); color: #ff8080; border: 1px solid #cc3333; }

/* Info box */
.info-box {
    background: #111827;
    border: 1px solid #1e2a3a;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    font-size: 0.88rem;
    color: #8fa3bf;
    line-height: 1.6;
    margin-top: 0.5rem;
}

/* Tabs styling override */
[data-testid="stTabs"] button {
    font-family: 'DM Sans', sans-serif;
    font-size: 0.88rem;
    letter-spacing: 0.04em;
    color: #5a7a93;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #00d2be !important;
    border-bottom-color: #00d2be !important;
}

/* DataFrame */
[data-testid="stDataFrame"] { border: 1px solid #1e2a3a; border-radius: 8px; }

/* Slider accent */
[data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stThumbValue"] { color: #00d2be !important; }

/* Upload area */
[data-testid="stFileUploader"] { border: 1px dashed #1e3a4a !important; border-radius: 10px !important; background: #0e1520 !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #006655, #00a08a);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'DM Sans', sans-serif;
    font-weight: 600;
    letter-spacing: 0.05em;
    padding: 0.6rem 1.8rem;
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #008870, #00c4a8);
    box-shadow: 0 4px 16px rgba(0,210,190,0.25);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.markdown("""
<div class="edu-header">
  <h1>🎓 Edu<span class="accent">KNN</span></h1>
  <p>K-Nearest Neighbours · Student Academic Performance Predictor</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load Data
# ─────────────────────────────────────────────
@st.cache_data
def load_data(source):
    # Try multiple locations for the zip file
    possible_paths = [
        "archive__1_.zip",                          # same folder as app.py
        "archive.zip",                              # alternate name
        "/mnt/user-data/uploads/archive__1_.zip",  # server path
    ]
    for zip_path in possible_paths:
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, "r") as z:
                with z.open("xAPI-Edu-Data.csv") as f:
                    return pd.read_csv(f)
    # Also try CSV directly
    for csv_path in ["xAPI-Edu-Data.csv", "data.csv"]:
        if os.path.exists(csv_path):
            return pd.read_csv(csv_path)
    return None

@st.cache_data
def preprocess(df):
    df2 = df.copy()
    cat_cols = df2.select_dtypes(include="object").columns.tolist()
    if "Class" in cat_cols:
        cat_cols.remove("Class")
    encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        df2[col] = le.fit_transform(df2[col].astype(str))
        encoders[col] = le
    le_class = LabelEncoder()
    df2["Class"] = le_class.fit_transform(df2["Class"])
    encoders["Class"] = le_class
    return df2, encoders

@st.cache_resource
def train_model(df_enc, k, weights):
    feature_cols = [c for c in df_enc.columns if c != "Class"]
    X = df_enc[feature_cols].values
    y = df_enc["Class"].values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
    model = KNeighborsClassifier(n_neighbors=k, weights=weights)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    cm  = confusion_matrix(y_test, preds)
    report = classification_report(y_test, preds, output_dict=True)
    return model, scaler, acc, cm, report, feature_cols

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Model Controls")

    data_source = "zip"
    uploaded = st.file_uploader("Upload your own CSV (optional)", type=["csv"])

    st.markdown("---")
    st.markdown("#### KNN Hyperparameters")
    k_val    = st.slider("Number of Neighbours (K)", 1, 40, 32)
    weights  = st.radio("Distance Weighting", ["uniform", "distance"], index=0)

    st.markdown("---")
    st.markdown("#### Accuracy vs K")
    run_sweep = st.checkbox("Run K-sweep (1–40)", value=False)

    st.markdown("---")
    st.markdown("""
    <div class="info-box">
    <b>Dataset:</b> xAPI-Edu-Data<br>
    <b>Classes:</b> L (Low) · M (Middle) · H (High)<br>
    <b>Algorithm:</b> K-Nearest Neighbours<br>
    <b>Best K found:</b> 32 (70.8% accuracy)
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Load / preprocess
# ─────────────────────────────────────────────
if uploaded is not None:
    df_raw = pd.read_csv(uploaded)
else:
    df_raw = load_data(None)

if df_raw is None:
    st.error("Could not load dataset. Please upload a CSV.")
    st.stop()

df_enc, encoders = preprocess(df_raw)
model, scaler, acc, cm, report, feature_cols = train_model(df_enc, k_val, weights)

# ─────────────────────────────────────────────
# Metric cards
# ─────────────────────────────────────────────
n_total = len(df_raw)
n_H = (df_raw["Class"] == "H").sum()
n_M = (df_raw["Class"] == "M").sum()
n_L = (df_raw["Class"] == "L").sum()

st.markdown(f"""
<div class="metric-row">
  <div class="metric-card">
    <div class="metric-val">{n_total}</div>
    <div class="metric-label">Total Students</div>
  </div>
  <div class="metric-card">
    <div class="metric-val">{acc*100:.1f}%</div>
    <div class="metric-label">Model Accuracy (K={k_val})</div>
  </div>
  <div class="metric-card">
    <div class="metric-val">{n_H}</div>
    <div class="metric-label">High Performers</div>
  </div>
  <div class="metric-card">
    <div class="metric-val">{n_M}</div>
    <div class="metric-label">Middle Performers</div>
  </div>
  <div class="metric-card">
    <div class="metric-val">{n_L}</div>
    <div class="metric-label">Low Performers</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Tabs
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict", "📊 Visualisations", "🧠 Model Metrics", "📋 Data Explorer"])

# ────────── TAB 1 · Predict ──────────
with tab1:
    st.markdown('<div class="section-title">Predict a Student\'s Performance Class</div>', unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("**📝 Engagement Metrics**")
        raisedhands       = st.slider("Raised Hands",        0, 100, 50)
        visited_resources = st.slider("Visited Resources",   0, 100, 40)
        announcements     = st.slider("Announcements View",  0, 100, 30)
        discussion        = st.slider("Discussion Posts",    0, 100, 25)

    with col_b:
        st.markdown("**👤 Student Profile**")
        gender    = st.selectbox("Gender",    ["M", "F"])
        stage     = st.selectbox("Stage",     ["lowerlevel", "MiddleSchool", "HighSchool"])
        semester  = st.selectbox("Semester",  ["F", "S"])
        absence   = st.selectbox("Absence Days", ["Under-7", "Above-7"])

    with col_c:
        st.markdown("**👨‍👩‍👧 Parent & School**")
        relation         = st.selectbox("Primary Contact", ["Father", "Mum"])
        parent_survey    = st.selectbox("Parent Survey Answered", ["Yes", "No"])
        school_satisfy   = st.selectbox("School Satisfaction",    ["Good", "Bad"])
        nationality      = st.selectbox("Nationality", ["KW","JO","SY","EG","USA","UK","IQ","LB","IRQ","IR","SA","Lybia","Palestine","Tunisia","Egypt","Morocco","Others"])
        topic            = st.selectbox("Subject Topic", ["IT","Math","Arabic","Science","English","Quran","Spanish","French","History","Biological","Chemistry","Geology"])
        grade            = st.selectbox("Grade",         ["G-04","G-05","G-06","G-07","G-08","G-09","G-10","G-11","G-12"])
        section          = st.selectbox("Section",       ["A","B","C"])

    st.markdown("")
    predict_btn = st.button("🔮 Predict Performance Class", use_container_width=True)

    if predict_btn:
        # Build input row matching training features
        sample = {
            "gender": gender,
            "NationalITy": nationality,
            "PlaceofBirth": nationality,   # proxy
            "StageID": stage,
            "GradeID": grade,
            "SectionID": section,
            "Topic": topic,
            "Semester": semester,
            "Relation": relation,
            "raisedhands": raisedhands,
            "VisITedResources": visited_resources,
            "AnnouncementsView": announcements,
            "Discussion": discussion,
            "ParentAnsweringSurvey": parent_survey,
            "ParentschoolSatisfaction": school_satisfy,
            "StudentAbsenceDays": absence,
        }
        row = pd.DataFrame([sample])
        cat_cols = row.select_dtypes(include="object").columns.tolist()
        for col in cat_cols:
            if col in encoders:
                le = encoders[col]
                val = row[col].values[0]
                if val in le.classes_:
                    row[col] = le.transform([val])
                else:
                    row[col] = 0
            else:
                row[col] = 0
        X_input = row[feature_cols].values.astype(float)
        X_scaled = scaler.transform(X_input)
        pred_enc = model.predict(X_scaled)[0]
        proba    = model.predict_proba(X_scaled)[0]
        le_class = encoders["Class"]
        pred_label = le_class.inverse_transform([pred_enc])[0]
        class_order = le_class.classes_

        labels_map = {"L": "Low", "M": "Middle", "H": "High"}
        badge_class = f"pred-{pred_label}"

        st.markdown("---")
        result_col, proba_col = st.columns([1, 2])
        with result_col:
            st.markdown("**Predicted Class**")
            st.markdown(f'<span class="pred-badge {badge_class}">{labels_map.get(pred_label, pred_label)} ({pred_label})</span>', unsafe_allow_html=True)
            desc = {
                "H": "This student shows strong engagement and is predicted to be a **High performer** 🌟",
                "M": "This student is on a moderate track, predicted **Middle performance** 📘",
                "L": "This student may need additional support — predicted **Low performance** ⚠️"
            }
            st.markdown(desc.get(pred_label, ""))

        with proba_col:
            st.markdown("**Class Probabilities**")
            fig_p, ax_p = plt.subplots(figsize=(5, 2.2))
            fig_p.patch.set_facecolor("#0f1117")
            ax_p.set_facecolor("#161b27")
            colors = ["#ff6b6b", "#ffe066", "#00e5a0"]
            bars = ax_p.barh(class_order, proba, color=colors, height=0.5, edgecolor="none")
            for bar, val in zip(bars, proba):
                ax_p.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                          f"{val:.1%}", va="center", color="#c9d1de", fontsize=9)
            ax_p.set_xlim(0, 1.15)
            ax_p.set_xlabel("Probability", color="#5a7a93", fontsize=8)
            ax_p.tick_params(colors="#8fa3bf", labelsize=9)
            ax_p.spines[:].set_visible(False)
            ax_p.tick_params(left=False, bottom=False)
            st.pyplot(fig_p, use_container_width=False)
            plt.close()

# ────────── TAB 2 · Visualisations ──────────
with tab2:
    st.markdown('<div class="section-title">Data Exploration & Distributions</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    # Class distribution
    with c1:
        fig1, ax1 = plt.subplots(figsize=(5, 3.5))
        fig1.patch.set_facecolor("#0f1117")
        ax1.set_facecolor("#161b27")
        counts = df_raw["Class"].value_counts()
        bar_colors = {"H": "#00e5a0", "M": "#ffe066", "L": "#ff6b6b"}
        ax1.bar(counts.index, counts.values, color=[bar_colors.get(c, "#00d2be") for c in counts.index],
                edgecolor="none", width=0.55)
        ax1.set_title("Class Distribution", color="#c9e8f0", fontsize=11, pad=10, fontweight="bold")
        ax1.set_xlabel("Performance Class", color="#5a7a93", fontsize=9)
        ax1.set_ylabel("Count", color="#5a7a93", fontsize=9)
        ax1.tick_params(colors="#8fa3bf")
        ax1.spines[:].set_color("#1e2a3a")
        for i, (cls, val) in enumerate(counts.items()):
            ax1.text(i, val + 2, str(val), ha="center", color="#c9d1de", fontsize=9)
        st.pyplot(fig1, use_container_width=True)
        plt.close()

    # Gender vs Class
    with c2:
        fig2, ax2 = plt.subplots(figsize=(5, 3.5))
        fig2.patch.set_facecolor("#0f1117")
        ax2.set_facecolor("#161b27")
        ct = pd.crosstab(df_raw["gender"], df_raw["Class"])
        ct.plot(kind="bar", ax=ax2, color=["#ff6b6b","#ffe066","#00e5a0"],
                edgecolor="none", width=0.6)
        ax2.set_title("Gender vs Performance", color="#c9e8f0", fontsize=11, pad=10, fontweight="bold")
        ax2.set_xlabel("Gender", color="#5a7a93", fontsize=9)
        ax2.set_ylabel("Count", color="#5a7a93", fontsize=9)
        ax2.tick_params(colors="#8fa3bf", axis="x", rotation=0)
        ax2.tick_params(colors="#8fa3bf", axis="y")
        ax2.spines[:].set_color("#1e2a3a")
        ax2.legend(title="Class", facecolor="#161b27", labelcolor="#c9d1de",
                   title_fontsize=8, fontsize=8, edgecolor="#1e2a3a")
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    c3, c4 = st.columns(2)

    # Raised hands boxplot by class
    with c3:
        fig3, ax3 = plt.subplots(figsize=(5, 3.5))
        fig3.patch.set_facecolor("#0f1117")
        ax3.set_facecolor("#161b27")
        palette = {"H": "#00e5a0", "M": "#ffe066", "L": "#ff6b6b"}
        groups = [df_raw[df_raw["Class"] == c]["raisedhands"].values for c in ["H","M","L"]]
        bp = ax3.boxplot(groups, labels=["H","M","L"], patch_artist=True,
                         medianprops=dict(color="#0f1117", linewidth=2),
                         whiskerprops=dict(color="#5a7a93"), capprops=dict(color="#5a7a93"),
                         flierprops=dict(marker="o", color="#5a7a93", markersize=3, alpha=0.5))
        for patch, col in zip(bp["boxes"], ["#00e5a0","#ffe066","#ff6b6b"]):
            patch.set_facecolor(col)
            patch.set_alpha(0.75)
        ax3.set_title("Raised Hands by Class", color="#c9e8f0", fontsize=11, pad=10, fontweight="bold")
        ax3.set_xlabel("Class", color="#5a7a93", fontsize=9)
        ax3.set_ylabel("Raised Hands (0-100)", color="#5a7a93", fontsize=9)
        ax3.tick_params(colors="#8fa3bf")
        ax3.spines[:].set_color("#1e2a3a")
        st.pyplot(fig3, use_container_width=True)
        plt.close()

    # Absence vs Class
    with c4:
        fig4, ax4 = plt.subplots(figsize=(5, 3.5))
        fig4.patch.set_facecolor("#0f1117")
        ax4.set_facecolor("#161b27")
        ct2 = pd.crosstab(df_raw["StudentAbsenceDays"], df_raw["Class"])
        ct2.plot(kind="bar", ax=ax4, color=["#ff6b6b","#ffe066","#00e5a0"],
                 edgecolor="none", width=0.55)
        ax4.set_title("Absence Days vs Performance", color="#c9e8f0", fontsize=11, pad=10, fontweight="bold")
        ax4.set_xlabel("Absence", color="#5a7a93", fontsize=9)
        ax4.set_ylabel("Count", color="#5a7a93", fontsize=9)
        ax4.tick_params(colors="#8fa3bf", axis="x", rotation=0)
        ax4.tick_params(colors="#8fa3bf", axis="y")
        ax4.spines[:].set_color("#1e2a3a")
        ax4.legend(title="Class", facecolor="#161b27", labelcolor="#c9d1de",
                   title_fontsize=8, fontsize=8, edgecolor="#1e2a3a")
        st.pyplot(fig4, use_container_width=True)
        plt.close()

    # Correlation heatmap
    st.markdown('<div class="section-title">Feature Correlation Heatmap</div>', unsafe_allow_html=True)
    num_cols = ["raisedhands", "VisITedResources", "AnnouncementsView", "Discussion"]
    fig5, ax5 = plt.subplots(figsize=(7, 3.5))
    fig5.patch.set_facecolor("#0f1117")
    ax5.set_facecolor("#161b27")
    corr = df_raw[num_cols].corr()
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, ax=ax5, cmap="coolwarm", annot=True, fmt=".2f",
                linewidths=0.5, linecolor="#0f1117",
                annot_kws={"size": 9, "color": "#e8eaf0"})
    ax5.tick_params(colors="#8fa3bf", labelsize=9)
    ax5.set_title("Correlation: Engagement Features", color="#c9e8f0", fontsize=11, pad=10)
    st.pyplot(fig5, use_container_width=False)
    plt.close()

    # K sweep
    if run_sweep:
        st.markdown('<div class="section-title">Accuracy vs K (1–40)</div>', unsafe_allow_html=True)
        acc_list = []
        feature_cols_sw = [c for c in df_enc.columns if c != "Class"]
        X_sw = df_enc[feature_cols_sw].values
        y_sw = df_enc["Class"].values
        X_tr, X_te, y_tr, y_te = train_test_split(X_sw, y_sw, test_size=0.25, random_state=42)
        sc_sw = StandardScaler()
        X_tr = sc_sw.fit_transform(X_tr)
        X_te = sc_sw.transform(X_te)
        for ki in range(1, 41):
            knn_i = KNeighborsClassifier(n_neighbors=ki, weights=weights)
            knn_i.fit(X_tr, y_tr)
            acc_list.append(accuracy_score(y_te, knn_i.predict(X_te)))

        fig6, ax6 = plt.subplots(figsize=(9, 3.5))
        fig6.patch.set_facecolor("#0f1117")
        ax6.set_facecolor("#161b27")
        ax6.plot(range(1, 41), acc_list, color="#00d2be", linewidth=2)
        ax6.fill_between(range(1, 41), acc_list, alpha=0.1, color="#00d2be")
        best_k_idx = int(np.argmax(acc_list))
        ax6.axvline(best_k_idx + 1, color="#ffe066", linestyle="--", linewidth=1.2, alpha=0.8)
        ax6.scatter([best_k_idx + 1], [acc_list[best_k_idx]], color="#ffe066", s=80, zorder=5)
        ax6.text(best_k_idx + 1.4, acc_list[best_k_idx], f"Best K={best_k_idx+1}\n{acc_list[best_k_idx]:.1%}",
                 color="#ffe066", fontsize=8.5)
        ax6.set_xlabel("K (Neighbours)", color="#5a7a93", fontsize=9)
        ax6.set_ylabel("Accuracy", color="#5a7a93", fontsize=9)
        ax6.set_title(f"K Sweep — weights='{weights}'", color="#c9e8f0", fontsize=11, pad=10)
        ax6.tick_params(colors="#8fa3bf")
        ax6.spines[:].set_color("#1e2a3a")
        ax6.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        st.pyplot(fig6, use_container_width=True)
        plt.close()

# ────────── TAB 3 · Model Metrics ──────────
with tab3:
    st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)

    le_class = encoders["Class"]
    class_names = le_class.classes_

    col_cm, col_rep = st.columns([1, 1])

    with col_cm:
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        fig_cm.patch.set_facecolor("#0f1117")
        ax_cm.set_facecolor("#161b27")
        im = ax_cm.imshow(cm, cmap="YlGnBu", aspect="auto")
        plt.colorbar(im, ax=ax_cm)
        ax_cm.set_xticks(range(len(class_names)))
        ax_cm.set_yticks(range(len(class_names)))
        ax_cm.set_xticklabels(class_names, color="#8fa3bf")
        ax_cm.set_yticklabels(class_names, color="#8fa3bf")
        ax_cm.set_xlabel("Predicted", color="#5a7a93", fontsize=9)
        ax_cm.set_ylabel("Actual", color="#5a7a93", fontsize=9)
        ax_cm.set_title(f"Confusion Matrix (K={k_val})", color="#c9e8f0", fontsize=11, pad=10)
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center",
                           color="#0f1117" if cm[i, j] > cm.max() * 0.5 else "#c9d1de",
                           fontsize=12, fontweight="bold")
        st.pyplot(fig_cm, use_container_width=True)
        plt.close()

    with col_rep:
        st.markdown("**Classification Report**")
        rep_rows = []
        for cls in class_names:
            if cls in report:
                r = report[cls]
                rep_rows.append({
                    "Class": cls,
                    "Precision": f"{r['precision']:.3f}",
                    "Recall":    f"{r['recall']:.3f}",
                    "F1-Score":  f"{r['f1-score']:.3f}",
                    "Support":   int(r['support']),
                })
        rep_df = pd.DataFrame(rep_rows)
        st.dataframe(rep_df, hide_index=True, use_container_width=True)

        st.markdown(f"""
        <div class="info-box">
        <b>Overall Accuracy:</b> {acc*100:.2f}%<br>
        <b>Macro Avg F1:</b> {report['macro avg']['f1-score']:.3f}<br>
        <b>Weighted Avg F1:</b> {report['weighted avg']['f1-score']:.3f}<br>
        <b>K:</b> {k_val} &nbsp;|&nbsp; <b>Weights:</b> {weights}<br>
        <b>Train/Test Split:</b> 75% / 25%
        </div>
        """, unsafe_allow_html=True)

# ────────── TAB 4 · Data Explorer ──────────
with tab4:
    st.markdown('<div class="section-title">Raw Dataset</div>', unsafe_allow_html=True)
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        sel_class = st.multiselect("Filter by Class", ["H", "M", "L"], default=["H","M","L"])
    with col_f2:
        sel_gender = st.multiselect("Filter by Gender", ["M", "F"], default=["M","F"])
    with col_f3:
        sel_absence = st.multiselect("Filter by Absence", ["Under-7", "Above-7"], default=["Under-7","Above-7"])

    filtered = df_raw[
        df_raw["Class"].isin(sel_class) &
        df_raw["gender"].isin(sel_gender) &
        df_raw["StudentAbsenceDays"].isin(sel_absence)
    ]
    st.markdown(f"**{len(filtered):,}** records shown out of {len(df_raw):,}")
    st.dataframe(filtered.reset_index(drop=True), use_container_width=True, height=380)

    st.markdown('<div class="section-title">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df_raw[["raisedhands","VisITedResources","AnnouncementsView","Discussion"]].describe().round(2),
                 use_container_width=True)

# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:2rem 0 1rem;color:#2a3a4a;font-size:0.78rem;letter-spacing:0.08em;">
  EDUKNN · BUILT WITH STREAMLIT · xAPI-EDU-DATA DATASET
</div>
""", unsafe_allow_html=True)
