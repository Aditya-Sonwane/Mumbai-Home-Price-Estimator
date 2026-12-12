"""Mumbai Home Price Estimator: describe a home, get an estimated price.

Run:  streamlit run app.py
"""
import json

import joblib
import streamlit as st

from src.config import METRICS_PATH, MODEL_PATH

st.set_page_config(page_title="Mumbai Home Price Estimator", page_icon="🏠", layout="centered")

st.markdown("""
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {max-width: 860px; padding-top: 2.2rem; padding-bottom: 3rem;}
.hero h1 {font-size: 2.2rem; margin: 0 0 .2rem 0; letter-spacing: -.5px;}
.hero p {color: #5b6b7c; font-size: 1.05rem; margin: 0 0 1.1rem 0;}
.st-key-form_card [class*="st-key-FormSubmitter"], .st-key-form_card [class*="st-key-FormSubmitter"] > div,
.st-key-form_card [data-testid="stFormSubmitButton"] {width: 100% !important;}
.st-key-form_card [data-testid="stFormSubmitButton"] button {width: 100%; padding: .65rem 1rem;}
.st-key-form_card [data-testid="stFormSubmitButton"] button p {font-size: 1.05rem; font-weight: 700;}
.result {background: #fff; border: 1px solid #dce6f2; border-left: 7px solid #1f6feb; border-radius: 14px;
         padding: 1.5rem 1.8rem; margin: 1.2rem 0 .8rem 0; box-shadow: 0 2px 10px rgba(31,111,235,.07);}
.result .label {color: #5b6b7c; font-size: .85rem; text-transform: uppercase; letter-spacing: 1px;}
.result .price {font-size: 3rem; font-weight: 800; color: #0b3d91; line-height: 1.1; margin: .15rem 0 .6rem 0;}
.result .row {display: flex; gap: 2.4rem; flex-wrap: wrap;}
.result .k {color: #5b6b7c; font-size: .8rem; text-transform: uppercase; letter-spacing: .8px;}
.result .v {font-size: 1.25rem; font-weight: 700; color: #1c2733;}
.note {color: #6b7a8a; font-size: .84rem; margin-top: 1.2rem;}
</style>
""", unsafe_allow_html=True)


def html(markup: str) -> None:
    """Render HTML. Whitespace is stripped so Markdown never mistakes indented lines for code."""
    st.markdown("".join(line.strip() for line in markup.splitlines()), unsafe_allow_html=True)


@st.cache_resource(show_spinner="Preparing the model for first use (about a minute)…")
def load_artifacts():
    try:
        if not (MODEL_PATH.exists() and METRICS_PATH.exists()):
            raise FileNotFoundError
        return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())
    except Exception:                      # missing, or saved with another scikit-learn version
        import train
        train.main()
        return joblib.load(MODEL_PATH), json.loads(METRICS_PATH.read_text())


def money(lakh: float) -> str:
    """Indian price format: lakh below one crore, crore above."""
    return f"₹ {lakh / 100:.2f} Cr" if lakh >= 100 else f"₹ {lakh:.1f} Lakh"


model, metrics = load_artifacts()
ui = metrics["ui"]
AGE_OPTIONS = {"New": "New", "Resale": "Resale", "Not sure": "Unknown"}

html("""<div class="hero"><h1>🏠 Mumbai Home Price Estimator</h1>
<p>Describe the home and get an estimated price.</p></div>""")

with st.container(key="form_card"):
    with st.form("home_form", border=True):
        c1, c2, c3 = st.columns([1.5, 1.2, 1])
        region = c1.selectbox("Locality", ui["regions"], index=ui["regions"].index(ui["default_region"]),
                              help="Start typing to search.")
        ptype = c2.selectbox("Property type", ui["types"])
        bhk = c3.selectbox("Bedrooms (BHK)", list(range(ui["bhk"][0], ui["bhk"][1] + 1)), index=1,
                           format_func=lambda n: f"{n} BHK")

        c4, c5, c6 = st.columns([1.5, 1.2, 1])
        area = c4.number_input("Area (sq ft)", min_value=150, max_value=10000,
                               value=int(round(ui["area_median"], -1)), step=10)
        status = c5.radio("Construction status", ui["statuses"])
        age = c6.radio("Listing", list(AGE_OPTIONS), help="New = builder sale, Resale = second-hand.")
        submitted = st.form_submit_button("Estimate price", type="primary")

if submitted:
    est = model.estimate(region, ptype, bhk, area, status, AGE_OPTIONS[age])
    html(f"""<div class="result">
      <div class="label">Estimated price</div>
      <div class="price">{money(est['price_lakh'])}</div>
      <div class="row">
        <div><div class="k">Likely range</div><div class="v">{money(est['low_lakh'])} – {money(est['high_lakh'])}</div></div>
        <div><div class="k">Price per sq ft</div><div class="v">₹ {est['per_sqft']:,.0f}</div></div>
      </div></div>""")

    size_per_bhk = area / bhk
    if size_per_bhk < 200 or size_per_bhk > 1800 or not ui["area_p01"] <= area <= ui["area_p99"]:
        st.warning("This size looks unusual for the number of bedrooms, so the estimate may be less reliable.",
                   icon="⚠️")

n = metrics["dataset"]["clean_rows"]
html(f'<div class="note">Based on {n:,} Mumbai property listings (Makaan.com, via Kaggle). '
     f'These are online asking prices, not final sale prices.</div>')
