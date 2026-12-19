import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Always load .env from the exact same folder as ui.py (for local development)
load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=True)


def get_secret(name: str, default: str = "") -> str:
    """Reads a config value from Streamlit Cloud secrets first, then local .env/environment."""
    try:
        if name in st.secrets:
            return str(st.secrets[name]).strip()
    except Exception:
        pass
    return os.getenv(name, default).strip()


API_BASE = get_secret("API_BASE", "http://127.0.0.1:8000").rstrip("/")
PREDICT_URL = f"{API_BASE}/predict"
LOCATIONS_URL = f"{API_BASE}/locations"
COMPS_URL = f"{API_BASE}/comps"
MARKET_URL = f"{API_BASE}/market-summary"
HISTORY_URL = f"{API_BASE}/history"
METRICS_URL = f"{API_BASE}/metrics"

st.set_page_config(page_title="Bengaluru Real Estate AI", layout="wide")
st.title("Bengaluru Real Estate Price Predictor & AI Advisor")


@st.cache_data(ttl=300)
def fetch_locations() -> list[str]:
    try:
        res = requests.get(LOCATIONS_URL, timeout=45)
        res.raise_for_status()
        return res.json().get("locations", ["Whitefield", "Indiranagar", "Other"])
    except requests.exceptions.RequestException:
        return ["Whitefield", "Indiranagar", "Electronic City", "Koramangala", "Other"]


def render_shap_chart(shap_breakdown: dict, base_value: float):
    items = sorted(shap_breakdown.items(), key=lambda x: abs(x[1]))
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in values]

    fig, ax = plt.subplots(figsize=(7, 3.2))
    bars = ax.barh(labels, values, color=colors, height=0.55)
    ax.axvline(0, color="#666666", linewidth=0.9)
    ax.set_xlabel("Price Impact (₹ Lakhs)")
    ax.set_title(f"Why this price? (SHAP impact vs. ₹{base_value:.1f}L Bengaluru baseline)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, val in zip(bars, values):
        offset = 0.8 if val >= 0 else -0.8
        align = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.1f}L",
            va="center",
            ha=align,
            fontsize=9,
        )

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


tab_manual, tab_agent, tab_market = st.tabs([
    "Manual Predictor + SHAP",
    "Gemini AI Advisor",
    "Market Explorer & History",
])

# --- TAB 1: Manual Property Predictor + SHAP + SQLite Comps ---
with tab_manual:
    st.caption("Get an ML price estimate, 80% confidence interval, SHAP breakdown, and real comparable listings.")

    locations = fetch_locations()
    default_idx = locations.index("Whitefield") if "Whitefield" in locations else 0

    location = st.selectbox("Bengaluru Locality", options=locations, index=default_idx)

    col1, col2 = st.columns(2)
    with col1:
        total_sqft = st.number_input("Total Area (sq. ft.)", min_value=300, max_value=20000, value=1650, step=50)
        bhk = st.slider("Bedrooms (BHK)", min_value=1, max_value=10, value=3)
    with col2:
        bath = st.slider("Bathrooms", min_value=1, max_value=10, value=3)
        balcony = st.slider("Balconies", min_value=0, max_value=5, value=2)

    if st.button("Predict & Explain Price", type="primary", use_container_width=True):
        payload = {
            "location": location,
            "total_sqft": float(total_sqft),
            "bhk": int(bhk),
            "bath": int(bath),
            "balcony": int(balcony),
        }
        try:
            with st.spinner("Running prediction & SHAP analysis..."):
                response = requests.post(PREDICT_URL, json=payload, timeout=45)
                response.raise_for_status()
                result = response.json()

            m1, m2, m3 = st.columns(3)
            m1.metric("Estimated Price", result["formatted_price"])
            m2.metric("80% Price Range", result["price_range_formatted"])
            m3.metric("Price / sq. ft.", f"₹{result['price_per_sqft_inr']:,.0f}")

            st.caption(
                f"Model: **{result['active_model']}** | Matched locality: **{result['matched_location']}**"
            )

            c_left, c_right = st.columns([1.2, 1])
            with c_left:
                render_shap_chart(result["shap_breakdown_lakhs"], result["base_value_lakhs"])
            with c_right:
                st.subheader(f"Real {bhk} BHK Comps in {result['matched_location']}")
                comps_res = requests.get(
                    COMPS_URL,
                    params={"location": result["matched_location"], "bhk": int(bhk), "limit": 5},
                    timeout=45,
                )
                if comps_res.ok:
                    comps_data = comps_res.json()
                    if comps_data["count"] > 0:
                        st.caption(
                            f"{comps_data['count']} matching listings | "
                            f"Median: ₹{comps_data['median_price_lakhs']}L | "
                            f"Avg ₹{comps_data['avg_price_per_sqft_inr']:,.0f}/sqft"
                        )
                        st.dataframe(
                            pd.DataFrame(comps_data["sample_listings"]),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.info("No exact BHK matches found in this locality.")
        except requests.exceptions.ConnectionError:
            st.error("Cannot reach FastAPI backend. Check that your API server is running and `API_BASE` is set correctly.")
        except requests.exceptions.HTTPError as err:
            st.error(f"API rejected the request: {err.response.text}")


# --- Tool 1: Bengaluru FastAPI ML Predictor ---
def predict_bengaluru_house_price(
    location: str,
    total_sqft: float,
    bhk: int,
    bath: int,
    balcony: int = 1,
) -> dict:
    """Predicts a Bengaluru property price, 80% confidence interval, and SHAP feature breakdown.

    Args:
        location: Bengaluru locality name (e.g., 'Whitefield', 'Indiranagar', 'Electronic City', 'HSR Layout').
        total_sqft: Total built-up area in square feet (300 to 30000).
        bhk: Number of bedrooms (e.g., 2, 3, 4).
        bath: Number of bathrooms.
        balcony: Number of balconies (default 1).
    """
    payload = {
        "location": location,
        "total_sqft": total_sqft,
        "bhk": bhk,
        "bath": bath,
        "balcony": balcony,
    }
    try:
        response = requests.post(PREDICT_URL, json=payload, timeout=45)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as err:
        return {"error": f"Failed to reach FastAPI server: {err}"}


# --- Tool 2: SQLite Comparable Listings Lookup ---
def get_comparable_listings(location: str, bhk: int, limit: int = 5) -> dict:
    """Queries the SQLite database for real comparable Bengaluru listings in a locality for a given BHK.

    Args:
        location: Bengaluru locality name (e.g., 'Whitefield', 'Indiranagar').
        bhk: Number of bedrooms (e.g., 2, 3, 4).
        limit: Number of sample listings to return (default 5).
    """
    try:
        response = requests.get(
            COMPS_URL,
            params={"location": location, "bhk": bhk, "limit": limit},
            timeout=45,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as err:
        return {"error": f"Failed to query comparable listings: {err}"}


# --- Tool 3: Indian Home Loan EMI + Stamp Duty Calculator ---
def calculate_indian_home_loan(
    property_price_lakhs: float,
    down_payment_percent: float = 20.0,
    annual_interest_rate: float = 8.5,
    loan_term_years: int = 20,
    stamp_duty_percent: float = 5.0,
    registration_percent: float = 1.0,
) -> dict:
    """Calculates monthly home loan EMI and Karnataka stamp duty/registration costs in INR.

    Args:
        property_price_lakhs: Property price in INR Lakhs (e.g., 125.0 means ₹1.25 Cr).
        down_payment_percent: Percentage of property price paid upfront (default 20%).
        annual_interest_rate: Annual home loan interest rate percentage (default 8.5%).
        loan_term_years: Loan tenure in years (default 20).
        stamp_duty_percent: State stamp duty percentage (default 5.0% for Karnataka properties above ₹45L).
        registration_percent: Property registration fee percentage (default 1.0%).
    """
    price_inr = property_price_lakhs * 100_000
    down_payment_inr = price_inr * (down_payment_percent / 100.0)
    loan_amount_inr = price_inr - down_payment_inr
    stamp_duty_inr = price_inr * (stamp_duty_percent / 100.0)
    registration_inr = price_inr * (registration_percent / 100.0)
    total_upfront_cash_inr = down_payment_inr + stamp_duty_inr + registration_inr

    monthly_rate = (annual_interest_rate / 100.0) / 12.0
    total_months = loan_term_years * 12

    if monthly_rate == 0:
        emi_inr = loan_amount_inr / total_months
    else:
        emi_inr = (
            loan_amount_inr
            * (monthly_rate * (1 + monthly_rate) ** total_months)
            / ((1 + monthly_rate) ** total_months - 1)
        )

    total_paid_inr = emi_inr * total_months
    total_interest_inr = total_paid_inr - loan_amount_inr

    return {
        "property_price_lakhs": round(property_price_lakhs, 2),
        "loan_amount_lakhs": round(loan_amount_inr / 100_000, 2),
        "monthly_emi_inr": round(emi_inr, 2),
        "down_payment_lakhs": round(down_payment_inr / 100_000, 2),
        "stamp_duty_and_registration_lakhs": round((stamp_duty_inr + registration_inr) / 100_000, 2),
        "total_upfront_cash_needed_lakhs": round(total_upfront_cash_inr / 100_000, 2),
        "total_interest_lakhs": round(total_interest_inr / 100_000, 2),
        "loan_term_years": loan_term_years,
    }


# --- TAB 2: 3-Tool Gemini AI Real Estate Advisor ---
with tab_agent:
    st.caption("Ask in plain English—Gemini chains your ML+SHAP model, SQLite market comps, and Indian EMI calculator.")

    selected_model = st.selectbox(
        "Model",
        ["gemini-3.5-flash-lite", "gemini-4-hydrogen"],
        index=0,
    )

    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        api_key = st.text_input(
            "Enter your Gemini API Key (or add GEMINI_API_KEY to .env / Streamlit Secrets):",
            type="password",
        ).strip()

    if api_key:
        def init_agent(key: str, model_name: str):
            # Keep client in session_state so Python does not close its HTTP connection
            st.session_state.genai_client = genai.Client(api_key=key)
            system_prompt = (
                "You are a data-driven Bengaluru real estate advisor with 3 live tools: "
                "(1) predict_bengaluru_house_price for ML price estimates, 80% confidence ranges, and SHAP explanations, "
                "(2) get_comparable_listings to pull real SQLite market comps in that locality, and "
                "(3) calculate_indian_home_loan for monthly EMI, Karnataka stamp duty, and upfront cash needed. "
                "When asked to evaluate or compare properties, cross-check the ML prediction against real SQLite comps, "
                "explain the top SHAP price drivers, and compute EMI when relevant."
            )
            st.session_state.agent_chat = st.session_state.genai_client.chats.create(
                model=model_name,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    tools=[
                        predict_bengaluru_house_price,
                        get_comparable_listings,
                        calculate_indian_home_loan,
                    ],
                ),
            )
            st.session_state.active_key = key
            st.session_state.active_model = model_name
            st.session_state.messages = []

        if (
            "genai_client" not in st.session_state
            or "agent_chat" not in st.session_state
            or st.session_state.get("active_key") != api_key
            or st.session_state.get("active_model") != selected_model
        ):
            init_agent(api_key, selected_model)

        if st.button("Reset Chat"):
            init_agent(api_key, selected_model)
            st.rerun()

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("e.g., Is ₹1.25 Cr fair for a 3 BHK 1650 sqft flat in Whitefield? Check comps & EMI"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                try:
                    with st.spinner("Running ML, SQLite Comps & EMI tools..."):
                        reply = st.session_state.agent_chat.send_message(prompt).text
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                except Exception as err:
                    st.error(f"Gemini API error: {err}")


# --- TAB 3: Market Explorer & Prediction History ---
with tab_market:
    st.caption("Live Bengaluru market analytics powered by SQLite + Plotly, plus your logged prediction history.")

    try:
        market = requests.get(MARKET_URL, timeout=45).json()
        metrics_info = requests.get(METRICS_URL, timeout=45).json()

        k1, k2 = st.columns(2)
        k1.metric("Cleaned Bengaluru Listings in SQLite", f"{market['total_listings']:,}")
        k2.metric("Active Production Model", metrics_info["winning_model"])

        ch1, ch2 = st.columns(2)
        with ch1:
            df_high = pd.DataFrame(market["priciest_localities"]).sort_values("avg_pps", ascending=True)
            fig_high = px.bar(
                df_high,
                x="avg_pps",
                y="location",
                orientation="h",
                title="Top 15 Priciest Localities (Avg ₹ / sq.ft)",
                labels={"avg_pps": "Avg ₹ / sq.ft", "location": ""},
                color="avg_pps",
                color_continuous_scale="Reds",
            )
            fig_high.update_layout(coloraxis_showscale=False, height=450)
            st.plotly_chart(fig_high, use_container_width=True)

        with ch2:
            df_low = pd.DataFrame(market["affordable_localities"]).sort_values("avg_pps", ascending=False)
            fig_low = px.bar(
                df_low,
                x="avg_pps",
                y="location",
                orientation="h",
                title="Top 15 Most Affordable Localities (Avg ₹ / sq.ft)",
                labels={"avg_pps": "Avg ₹ / sq.ft", "location": ""},
                color="avg_pps",
                color_continuous_scale="Greens_r",
            )
            fig_low.update_layout(coloraxis_showscale=False, height=450)
            st.plotly_chart(fig_low, use_container_width=True)

        st.subheader("Model Benchmark (5-Fold CV & Test Set)")
        bench_df = pd.DataFrame(metrics_info["benchmark"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(bench_df, use_container_width=True, hide_index=True)

        st.subheader("Recent Prediction History (Logged in SQLite)")
        hist = requests.get(HISTORY_URL, params={"limit": 15}, timeout=45).json()["history"]
        if hist:
            st.dataframe(pd.DataFrame(hist), use_container_width=True, hide_index=True)
        else:
            st.info("No predictions logged yet—run a prediction in Tab 1 or Tab 2 and refresh!")
    except requests.exceptions.RequestException:
        st.error("Cannot reach FastAPI backend. Check that your API server is running and `API_BASE` is set correctly.")