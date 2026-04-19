import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bike Rental Predictor",
    page_icon="🚲",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
h1, h2, h3 { font-family: 'Syne', sans-serif !important; }

.stApp { background-color: #0d1117; color: #e6edf3; }
section[data-testid="stSidebar"] { background-color: #161b22; border-right: 1px solid #30363d; }
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

/* ── Header banner ── */
.header-banner {
    background: linear-gradient(135deg, #0d1f2d 0%, #0d2137 50%, #0d1117 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
}
.header-banner h1 {
    font-size: 2rem;
    font-weight: 800;
    color: #38bdf8;
    margin: 0 0 0.3rem 0;
    letter-spacing: -0.5px;
}
.header-banner p { color: #8b949e; margin: 0; font-size: 0.95rem; }

/* ── Section labels ── */
.section-label {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 0.75rem;
    margin-top: 1.5rem;
}

/* ── Result cards ── */
.result-high {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #34d399;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.result-moderate {
    background: linear-gradient(135deg, #1c1a05, #2d2a08);
    border: 1px solid #fbbf24;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.result-low {
    background: linear-gradient(135deg, #0c1a2e, #0f2340);
    border: 1px solid #38bdf8;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.result-vhigh {
    background: linear-gradient(135deg, #3b0f0f, #4c1212);
    border: 1px solid #f87171;
    border-radius: 12px;
    padding: 1.5rem 2rem;
    text-align: center;
}
.result-high h2     { color: #34d399; font-size: 1.8rem; margin: 0.3rem 0; }
.result-moderate h2 { color: #fbbf24; font-size: 1.8rem; margin: 0.3rem 0; }
.result-low h2      { color: #38bdf8; font-size: 1.8rem; margin: 0.3rem 0; }
.result-vhigh h2    { color: #f87171; font-size: 1.8rem; margin: 0.3rem 0; }
.result-label {
    font-size: 0.75rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #8b949e;
}

/* ── Metric cards ── */
.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    text-align: center;
}
.metric-card .value {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #38bdf8;
}
.metric-card .label { font-size: 0.75rem; color: #8b949e; margin-top: 0.2rem; }

/* ── Inputs ── */
.stSelectbox label, .stNumberInput label, .stSlider label {
    color: #8b949e !important;
    font-size: 0.85rem !important;
}
div[data-testid="stSelectbox"] > div,
div[data-testid="stNumberInput"] div input {
    background-color: #21262d !important;
    border-color: #30363d !important;
    color: #e6edf3 !important;
}

/* ── Slider ── */
.stSlider > div > div > div { background: linear-gradient(90deg,#38bdf8,#34d399) !important; }
.stSlider > div > div > div > div {
    background: white !important;
    border: 2px solid #38bdf8 !important;
    box-shadow: 0 0 8px rgba(56,189,248,0.5) !important;
}

/* ── Button ── */
.stButton button {
    background: linear-gradient(135deg, #0ea5e9, #0284c7);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Syne', sans-serif;
    font-weight: 700;
    font-size: 1rem;
    padding: 0.65rem 2rem;
    width: 100%;
    transition: all 0.2s ease;
    letter-spacing: 0.5px;
}
.stButton button:hover {
    background: linear-gradient(135deg, #0284c7, #0369a1);
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(56,189,248,0.3);
}

/* ── Progress bar ── */
.stProgress > div > div { background: linear-gradient(90deg, #38bdf8, #34d399); }

hr { border-color: #30363d; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    font-family: 'Syne', sans-serif !important;
    color: #e6edf3 !important;
}
section[data-testid="stSidebar"] code {
    background: rgba(56,189,248,0.12) !important;
    color: #38bdf8 !important;
    border-radius: 4px; padding: 1px 5px;
}

/* ── Expander ── */
.streamlit-expanderHeader {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    border-radius: 10px !important;
    color: #e6edf3 !important;
}
.streamlit-expanderContent {
    background: #0d1117 !important;
    border: 1px solid #30363d !important;
    border-top: none !important;
    border-radius: 0 0 10px 10px !important;
}

.stDataFrame { background: #161b22 !important; border-radius: 10px !important; }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #161b22; }
::-webkit-scrollbar-thumb { background: #38bdf8; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── JS MutationObserver: fix BaseWeb dropdown popup ───────────────────────────
st.markdown("""
<script>
(function() {
    function stylePopup(node) {
        if (node.nodeType !== 1) return;
        const isPopover = node.dataset && (
            node.dataset.baseweb === 'popover' ||
            node.dataset.baseweb === 'menu' ||
            node.dataset.baseweb === 'select'
        );
        const menu = node.querySelector
            ? node.querySelector('[data-baseweb="menu"], ul[role="listbox"]')
            : null;
        if (isPopover || menu) {
            const target = menu || node;
            target.style.background   = '#161b22';
            target.style.border       = '1px solid #30363d';
            target.style.borderRadius = '10px';
            target.style.boxShadow    = '0 8px 32px rgba(0,0,0,0.6)';
            target.style.overflow     = 'hidden';
            const items = target.querySelectorAll('li, [role="option"]');
            items.forEach(item => {
                item.style.background  = 'transparent';
                item.style.color       = '#e6edf3';
                item.style.fontFamily  = 'DM Sans, sans-serif';
                item.style.fontSize    = '14px';
                item.style.padding     = '9px 16px';
                item.addEventListener('mouseenter', function() {
                    this.style.background = 'rgba(56,189,248,0.12)';
                    this.style.color = '#38bdf8';
                });
                item.addEventListener('mouseleave', function() {
                    this.style.background = 'transparent';
                    this.style.color = '#e6edf3';
                });
            });
            const selected = target.querySelector('[aria-selected="true"]');
            if (selected) {
                selected.style.background = 'rgba(56,189,248,0.18)';
                selected.style.color      = '#38bdf8';
                selected.style.fontWeight = '600';
            }
        }
        if (node.children) Array.from(node.children).forEach(stylePopup);
    }
    const observer = new MutationObserver(function(mutations) {
        mutations.forEach(function(mutation) {
            mutation.addedNodes.forEach(function(node) {
                stylePopup(node);
                if (node.querySelectorAll) {
                    node.querySelectorAll('[data-baseweb="menu"],[data-baseweb="popover"],ul[role="listbox"]')
                        .forEach(stylePopup);
                }
            });
        });
    });
    observer.observe(document.body, { childList: true, subtree: true });
})();
</script>
""", unsafe_allow_html=True)


# ── Model Loading ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "bikemodel.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)

try:
    bundle       = load_model()
    model        = bundle["model"]
    transformer  = bundle["transformer"]
    model_name   = bundle["model_name"]
    feature_cols = bundle["feature_cols"]
    metrics      = bundle.get("metrics", {})
except FileNotFoundError:
    st.error("`bikemodel.pkl` not found. Run the notebook's Step 11 save cell first, then place the file next to app.py.")
    st.stop()
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="header-banner">
    <h1>🚲 Bike Sharing Demand Predictor</h1>
    <p>Predict the <b>total number of bike rentals</b> on a given day based on
    weather conditions, seasonal patterns, and calendar features.</p>
</div>
""", unsafe_allow_html=True)


# ── Layout ────────────────────────────────────────────────────────────────────
left, right = st.columns([3, 2], gap="large")

with left:

    # ── Calendar ─────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Calendar</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    season = c1.selectbox(
        "Season",
        options=[1, 2, 3, 4],
        format_func=lambda x: {1: "🌱 Spring", 2: "☀️ Summer", 3: "🍂 Fall", 4: "❄️ Winter"}[x]
    )
    yr = c2.selectbox(
        "Year",
        options=[0, 1],
        format_func=lambda x: "2011" if x == 0 else "2012"
    )

    c3, c4 = st.columns(2)
    weekday = c3.selectbox(
        "Day of Week",
        options=list(range(7)),
        format_func=lambda x: ["Sunday","Monday","Tuesday","Wednesday","Thursday","Friday","Saturday"][x]
    )
    holiday = c4.selectbox(
        "Holiday",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    workingday = st.selectbox(
        "Working Day",
        options=[0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes"
    )

    # ── Weather ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">Weather Conditions</div>', unsafe_allow_html=True)

    weathersit = st.selectbox(
        "Weather Situation",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "☀️ Clear / Few clouds",
            2: "🌥️ Mist / Cloudy",
            3: "🌧️ Light Snow / Rain",
            4: "⛈️ Heavy Rain / Storm"
        }[x]
    )

    c5, c6 = st.columns(2)
    temp  = c5.slider("Temperature (Normalized)",         min_value=0.0, max_value=1.0, value=0.5, step=0.01,
                      help="0 = coldest (~-8°C), 1 = hottest (~39°C)")
    atemp = c6.slider("Feeling Temperature (Normalized)", min_value=0.0, max_value=1.0, value=0.5, step=0.01,
                      help="0 = coldest feel, 1 = hottest feel")

    windspeed = st.slider("Wind Speed (Normalized)", min_value=0.0, max_value=1.0, value=0.2, step=0.01,
                          help="0 = calm, 1 = max speed (~67 km/h)")

    predict_btn = st.button("🔮 Predict Bike Rentals", use_container_width=True)


# ── Results Panel ─────────────────────────────────────────────────────────────
with right:
    st.markdown('<div class="section-label">Prediction Result</div>', unsafe_allow_html=True)

    if predict_btn:
        try:
            input_dict = {
                "season":     season,
                "yr":         yr,
                "holiday":    holiday,
                "weekday":    weekday,
                "workingday": workingday,
                "weathersit": weathersit,
                "temp":       temp,
                "atemp":      atemp,
                "windspeed":  windspeed,
            }
            input_df     = pd.DataFrame([input_dict])[feature_cols]
            input_scaled = transformer.transform(input_df)
            prediction   = max(0, round(model.predict(input_scaled)[0]))

            if prediction < 1500:
                css_cls    = "result-low"
                demand     = "Low Demand Day"
                note       = "Minimal bike availability needed."
                note_color = "#7dd3fc"
            elif prediction < 3500:
                css_cls    = "result-moderate"
                demand     = "Moderate Demand Day"
                note       = "Standard fleet deployment recommended."
                note_color = "#fde68a"
            elif prediction < 5500:
                css_cls    = "result-high"
                demand     = "High Demand Day"
                note       = "Increase availability at key stations."
                note_color = "#a7f3d0"
            else:
                css_cls    = "result-vhigh"
                demand     = "Very High Demand Day"
                note       = "Maximum fleet deployment required."
                note_color = "#fca5a5"

            st.markdown(f"""
            <div class="{css_cls}">
                <div class="result-label">Predicted Rentals</div>
                <h2>{prediction:,} bikes</h2>
                <p style="color:{note_color}; margin:0;">{demand} — <b>{note}</b></p>
            </div>
            """, unsafe_allow_html=True)

            # ── Demand gauge ─────────────────────────────────────────────────
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-label">Demand Level (out of ~8,700 max)</div>',
                        unsafe_allow_html=True)
            st.progress(min(prediction / 8700, 1.0))
            st.markdown(f"""
            <div style="text-align:center; font-size:1.8rem; font-family:Syne;
                        font-weight:700; color:#38bdf8;">
                {prediction / 8700:.1%}
            </div>
            """, unsafe_allow_html=True)

            # ── Model metrics ─────────────────────────────────────────────────
            if metrics:
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="section-label">Model Performance (Test Set)</div>',
                            unsafe_allow_html=True)
                m1, m2, m3 = st.columns(3)
                m1.markdown(f"""
                <div class="metric-card">
                    <div class="value">{metrics.get('test_r2', 0):.3f}</div>
                    <div class="label">R² Score</div>
                </div>""", unsafe_allow_html=True)
                m2.markdown(f"""
                <div class="metric-card">
                    <div class="value">{metrics.get('mae', 0):,.0f}</div>
                    <div class="label">MAE (rentals)</div>
                </div>""", unsafe_allow_html=True)
                m3.markdown(f"""
                <div class="metric-card">
                    <div class="value">{metrics.get('rmse', 0):,.0f}</div>
                    <div class="label">RMSE (rentals)</div>
                </div>""", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction error: {e}")

    else:
        st.markdown("""
        <div style="background:#161b22; border:1px dashed #30363d; border-radius:12px;
                    padding:3rem 2rem; text-align:center; color:#8b949e;">
            <div style="font-size:2.5rem; margin-bottom:1rem;">🚲</div>
            <div style="font-family:Syne; font-size:1rem; font-weight:600; color:#8b949e;">
                Fill in the day's details and click Predict
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Active Model Card ─────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:#161b22; border:1px solid #30363d; border-radius:10px;
                padding:1rem 1.25rem;">
        <div style="font-size:0.7rem; letter-spacing:2px; color:#38bdf8;
                    text-transform:uppercase; font-weight:700; margin-bottom:0.5rem;">
            Active Model
        </div>
        <div style="font-family:Syne; font-weight:700; color:#e6edf3;">{model_name}</div>
        <div style="color:#8b949e; font-size:0.82rem; margin-top:0.25rem;">
            StandardScaler · RandomizedSearchCV · 80/20 Train-Test Split
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Reference Expanders ───────────────────────────────────────────────────
    with st.expander("📖 Weather Situation Reference"):
        weather_map = {
            1: "☀️ Clear, Few clouds, Partly cloudy",
            2: "🌥️ Mist + Cloudy, Mist + Broken clouds",
            3: "🌧️ Light Snow, Light Rain + Thunderstorm",
            4: "⛈️ Heavy Rain, Ice Pallets, Thunderstorm + Fog"
        }
        for num, label in weather_map.items():
            st.markdown(
                f"<span style='color:#38bdf8; font-weight:700;'>{num}</span> → {label}",
                unsafe_allow_html=True
            )

    with st.expander("📖 Temperature Reference"):
        st.markdown("""
        <span style='color:#38bdf8; font-weight:700;'>temp</span>
        — Normalized by dividing by 41 (max °C)<br>
        <span style='color:#38bdf8; font-weight:700;'>atemp</span>
        — Normalized feeling temperature by dividing by 50<br>
        <span style='color:#38bdf8; font-weight:700;'>windspeed</span>
        — Normalized by dividing by 67 (max km/h)
        """, unsafe_allow_html=True)
