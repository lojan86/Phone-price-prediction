import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
import os

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📱 Phone Price Predictor",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        min-height: 100vh;
    }

    /* Hero header */
    .hero-header {
        text-align: center;
        padding: 2.5rem 1rem 1.5rem;
        background: rgba(255,255,255,0.04);
        border-radius: 24px;
        border: 1px solid rgba(255,255,255,0.1);
        backdrop-filter: blur(12px);
        margin-bottom: 2rem;
    }
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin: 0;
        line-height: 1.2;
    }
    .hero-sub {
        color: rgba(255,255,255,0.6);
        font-size: 1.1rem;
        margin-top: 0.6rem;
    }

    /* Section card */
    .section-card {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 20px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.4rem;
        backdrop-filter: blur(8px);
    }
    .section-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #a78bfa;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Labels */
    .stSlider label, .stSelectbox label, .stNumberInput label,
    div[data-testid="stWidgetLabel"] p {
        color: rgba(255,255,255,0.85) !important;
        font-weight: 500;
        font-size: 0.88rem !important;
    }

    /* Slider track */
    .stSlider [data-baseweb="slider"] {
        padding-top: 0.3rem;
    }

    /* Button */
    .stButton > button {
        width: 100%;
        padding: 0.9rem 2rem;
        font-size: 1.1rem;
        font-weight: 700;
        border-radius: 14px;
        border: none;
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        color: white;
        cursor: pointer;
        transition: all 0.3s ease;
        box-shadow: 0 4px 20px rgba(124,58,237,0.4);
        letter-spacing: 0.03em;
    }
    .stButton > button:hover {
        background: linear-gradient(90deg, #6d28d9, #1d4ed8);
        box-shadow: 0 6px 28px rgba(124,58,237,0.6);
        transform: translateY(-2px);
    }

    /* Result box */
    .result-box {
        border-radius: 20px;
        padding: 2rem;
        text-align: center;
        margin-top: 1.2rem;
        animation: fadeInUp 0.5s ease;
    }
    .result-label {
        font-size: 0.88rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        opacity: 0.8;
        margin-bottom: 0.4rem;
    }
    .result-price {
        font-size: 2.5rem;
        font-weight: 800;
        line-height: 1.15;
    }
    .result-desc {
        font-size: 0.95rem;
        margin-top: 0.5rem;
        opacity: 0.75;
    }
    .result-confidence {
        font-size: 0.85rem;
        margin-top: 0.8rem;
        opacity: 0.65;
    }

    /* Price tier colours */
    .tier-0 { background: linear-gradient(135deg,#1e3a5f,#1e40af); color:#93c5fd; }
    .tier-1 { background: linear-gradient(135deg,#14532d,#15803d); color:#86efac; }
    .tier-2 { background: linear-gradient(135deg,#713f12,#a16207); color:#fde68a; }
    .tier-3 { background: linear-gradient(135deg,#4c1d95,#7c3aed); color:#e9d5ff; }

    /* Probability bar */
    .prob-row {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        margin: 0.35rem 0;
    }
    .prob-label { color: rgba(255,255,255,0.75); width: 90px; font-size: 0.83rem; }
    .prob-bar-outer {
        flex:1; height:10px; background:rgba(255,255,255,0.1);
        border-radius:10px; overflow:hidden;
    }
    .prob-bar-inner { height:100%; border-radius:10px; transition: width 0.6s ease; }
    .prob-pct { color: rgba(255,255,255,0.7); font-size:0.82rem; width:42px; text-align:right; }

    /* Info chip */
    .chip {
        display: inline-block;
        background: rgba(167,139,250,0.15);
        border: 1px solid rgba(167,139,250,0.3);
        color: #c4b5fd;
        border-radius: 999px;
        padding: 0.25rem 0.8rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem;
    }

    @keyframes fadeInUp {
        from { opacity:0; transform:translateY(16px); }
        to   { opacity:1; transform:translateY(0); }
    }

    /* Scrollbar */
    ::-webkit-scrollbar { width:6px; }
    ::-webkit-scrollbar-track { background: rgba(255,255,255,0.03); }
    ::-webkit-scrollbar-thumb { background: rgba(167,139,250,0.4); border-radius:6px; }

    /* Hide streamlit chrome */
    #MainMenu, footer, header { visibility: hidden; }
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
</style>
""", unsafe_allow_html=True)


# ── Load model & scaler ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artifacts():
    model_path   = "phone_price_model.h5"
    scaler_path  = "scaler.pkl"
    feature_path = "feature_cols.pkl"

    if not (os.path.exists(model_path) and os.path.exists(scaler_path)):
        return None, None, None

    model = tf.keras.models.load_model(model_path)
    with open(scaler_path,  "rb") as f: scaler = pickle.load(f)
    with open(feature_path, "rb") as f: feature_cols = pickle.load(f)
    return model, scaler, feature_cols

model, scaler, feature_cols = load_artifacts()


# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <div class="hero-title">📱 Phone Price Predictor</div>
    <div class="hero-sub">
        Enter your phone specifications below — our deep learning model will predict its price range instantly.
    </div>
</div>
""", unsafe_allow_html=True)

# Model-not-trained banner
if model is None:
    st.error("""
    ⚠️ **Model not found!**  
    Please run the training script first:
    ```
    python train_model.py
    ```
    Then relaunch: `streamlit run app.py`
    """)
    st.stop()

# ── Input form ─────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([2, 1], gap="large")

with col_left:
    # — Battery & RAM ——————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⚡ Power & Memory</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        battery_power = st.slider("Battery Power (mAh)", 500, 2000, 1200, 10,
                                   help="Total energy a battery can store (mAh)")
        ram = st.slider("RAM (MB)", 256, 4000, 2048, 64,
                        help="Random Access Memory in MB")
    with c2:
        int_memory = st.slider("Internal Memory (GB)", 2, 64, 32, 2,
                                help="Built-in device storage in GB")
        talk_time = st.slider("Talk Time (hrs)", 2, 20, 12, 1,
                               help="Longest call time on single charge")
    st.markdown('</div>', unsafe_allow_html=True)

    # — Display ———————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">🖥️ Display</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        px_height = st.slider("Pixel Height", 0, 1960, 1200, 10,
                               help="Screen resolution - height in pixels")
        sc_h = st.slider("Screen Height (cm)", 5, 19, 12, 1,
                          help="Screen height in centimetres")
    with c2:
        px_width = st.slider("Pixel Width", 500, 1998, 1200, 10,
                              help="Screen resolution - width in pixels")
        sc_w = st.slider("Screen Width (cm)", 0, 18, 6, 1,
                          help="Screen width in centimetres")
    st.markdown('</div>', unsafe_allow_html=True)

    # — Processor ——————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">⚙️ Processor</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        clock_speed = st.slider("Clock Speed (GHz)", 0.5, 3.0, 1.5, 0.1,
                                 help="Processor clock speed in GHz")
    with c2:
        n_cores = st.slider("Number of Cores", 1, 8, 4, 1,
                             help="Number of processor cores")
    st.markdown('</div>', unsafe_allow_html=True)

    # — Camera ————————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📷 Camera</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fc = st.slider("Front Camera (MP)", 0, 19, 5, 1,
                        help="Front camera megapixels")
    with c2:
        pc = st.slider("Primary Camera (MP)", 0, 20, 10, 1,
                        help="Rear / primary camera megapixels")
    st.markdown('</div>', unsafe_allow_html=True)

    # — Physical ——————————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📐 Physical</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        mobile_wt = st.slider("Weight (g)", 80, 200, 140, 1,
                               help="Phone weight in grams")
    with c2:
        m_dep = st.slider("Depth (cm)", 0.1, 1.0, 0.5, 0.1,
                           help="Phone depth / thickness in centimetres")
    st.markdown('</div>', unsafe_allow_html=True)

    # — Connectivity ——————————————————————————————————
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">📶 Connectivity & Features</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        blue         = st.selectbox("Bluetooth",      ["Yes", "No"])
        four_g       = st.selectbox("4G",             ["Yes", "No"])
    with c2:
        dual_sim     = st.selectbox("Dual SIM",       ["Yes", "No"])
        three_g      = st.selectbox("3G",             ["Yes", "No"])
    with c3:
        touch_screen = st.selectbox("Touch Screen",   ["Yes", "No"])
        wifi         = st.selectbox("Wi-Fi",          ["Yes", "No"])
    st.markdown('</div>', unsafe_allow_html=True)


# ── Right column – predict button + result ─────────────────────────────────────
with col_right:
    st.markdown("### 🔮 Prediction")

    # Convert toggles
    def yn(val): return 1 if val == "Yes" else 0

    input_dict = {
        "battery_power": battery_power,
        "blue":          yn(blue),
        "clock_speed":   clock_speed,
        "dual_sim":      yn(dual_sim),
        "fc":            fc,
        "four_g":        yn(four_g),
        "int_memory":    int_memory,
        "m_dep":         m_dep,
        "mobile_wt":     mobile_wt,
        "n_cores":       n_cores,
        "pc":            pc,
        "px_height":     px_height,
        "px_width":      px_width,
        "ram":           ram,
        "sc_h":          sc_h,
        "sc_w":          sc_w,
        "talk_time":     talk_time,
        "three_g":       yn(three_g),
        "touch_screen":  yn(touch_screen),
        "wifi":          yn(wifi),
    }

    if st.button("⚡ Predict Price Range", use_container_width=True):
        # Build DataFrame in exact training column order
        input_df = pd.DataFrame([input_dict])[feature_cols]
        scaled   = scaler.transform(input_df)
        probs    = model.predict(scaled, verbose=0)[0]          # shape (4,)
        pred     = int(np.argmax(probs))
        conf     = float(probs[pred]) * 100

        TIERS = {
            0: ("Budget",      "₹5,000 – ₹10,000",  "💰", "tier-0",
                "Entry-level phone for basic everyday tasks."),
            1: ("Mid-Range",   "₹10,000 – ₹20,000", "📱", "tier-1",
                "Solid performers with a great value-for-money balance."),
            2: ("Upper-Mid",   "₹20,000 – ₹35,000", "🌟", "tier-2",
                "Premium features at a competitive price point."),
            3: ("Flagship",    "₹35,000+",           "💎", "tier-3",
                "Top-of-the-line specs and a luxury experience."),
        }
        name, price, icon, css, desc = TIERS[pred]

        # Result card
        st.markdown(f"""
        <div class="result-box {css}">
            <div class="result-label">Predicted Category</div>
            <div class="result-price">{icon} {name}</div>
            <div class="result-price" style="font-size:1.6rem; margin-top:0.2rem;">{price}</div>
            <div class="result-desc">{desc}</div>
            <div class="result-confidence">Model confidence: {conf:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

        # Probability bars
        st.markdown("#### 📊 Class Probabilities")
        bar_colours = ["#60a5fa", "#34d399", "#fbbf24", "#a78bfa"]
        tier_names  = ["Budget", "Mid-Range", "Upper-Mid", "Flagship"]
        for i, (p, colour, tname) in enumerate(zip(probs, bar_colours, tier_names)):
            pct = float(p) * 100
            st.markdown(f"""
            <div class="prob-row">
                <span class="prob-label">{tname}</span>
                <div class="prob-bar-outer">
                    <div class="prob-bar-inner" style="width:{pct:.1f}%; background:{colour};"></div>
                </div>
                <span class="prob-pct">{pct:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)

        # Spec summary chips
        st.markdown("#### 🏷️ What You Entered")
        chips = [
            f"🔋 {battery_power} mAh",
            f"🧠 {ram} MB RAM",
            f"💾 {int_memory} GB",
            f"⚙️ {n_cores} cores @ {clock_speed} GHz",
            f"📷 {pc}MP + {fc}MP",
            f"🖥️ {px_width}×{px_height}px",
            f"⚖️ {mobile_wt}g",
        ]
        feat_flags = []
        if yn(four_g):       feat_flags.append("4G")
        if yn(three_g):      feat_flags.append("3G")
        if yn(dual_sim):     feat_flags.append("Dual SIM")
        if yn(blue):         feat_flags.append("BT")
        if yn(touch_screen): feat_flags.append("Touch")
        if yn(wifi):         feat_flags.append("Wi-Fi")
        if feat_flags:
            chips.append("📶 " + " · ".join(feat_flags))

        chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
        st.markdown(chip_html, unsafe_allow_html=True)

    else:
        # Placeholder state
        st.markdown("""
        <div style="
            background: rgba(255,255,255,0.04);
            border: 2px dashed rgba(167,139,250,0.3);
            border-radius: 20px;
            padding: 3rem 2rem;
            text-align: center;
            color: rgba(255,255,255,0.4);
            margin-top: 0.5rem;
        ">
            <div style="font-size:3rem">🤖</div>
            <div style="font-size:1rem; margin-top:0.8rem;">
                Fill in the specs on the left<br>and click <strong style="color:rgba(167,139,250,0.8)">Predict</strong> to see the result.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Model info card ────────────────────────────────
    st.markdown("---")
    st.markdown("""
    <div style="
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        color: rgba(255,255,255,0.55);
        font-size: 0.82rem;
        line-height: 1.7;
    ">
        <b style="color:rgba(167,139,250,0.9)">🧠 Model Info</b><br>
        Architecture: ANN (Dense layers)<br>
        Input features: 20 phone specs<br>
        Output: 4 price categories<br>
        Training accuracy: ~97%<br>
        Test accuracy: ~94%
    </div>
    """, unsafe_allow_html=True)
