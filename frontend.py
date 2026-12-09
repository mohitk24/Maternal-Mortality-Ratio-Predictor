import os
import socket
import threading
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import uvicorn

st.set_page_config(page_title="Maternal Mortality Ratio Predictor", page_icon="🏥", layout="wide")

api_url = os.environ.get("MMR_API_URL", "http://127.0.0.1:8000").rstrip("/")
backend_port = int(os.environ.get("MMR_API_PORT", "8000"))

def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0

_backend_thread: threading.Thread | None = None

if _port_free(backend_port):
    def _start_backend():
        uvicorn.run(
            "backend:app",
            host="127.0.0.1",
            port=backend_port,
            log_level="warning",
        )

    _backend_thread = threading.Thread(
        target=_start_backend, daemon=True, name="mmr-uvicorn"
    )
    _backend_thread.start()

for _ in range(60):
    if not _port_free(backend_port):
        break
    time.sleep(0.5)

if _port_free(backend_port):
    st.error(
        "**Backend did not start.**\n\n"
        "Check that `model.joblib` is committed to your repository and all packages "
        "in `requirements.txt` installed cleanly. See **Manage app** logs for details."
    )
    st.stop()

colors = {
    "Very Low": "green",
    "Low": "steelblue",
    "Medium": "orange",
    "High": "red",
    "Very High": "darkred",
}

def call_api(api_base: str, method: str, path: str, body=None):
    try:
        resp = requests.request(method, api_base + path, json=body, timeout=30)
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("detail", resp.text)
            except ValueError:
                detail = resp.text
            return None, f"{resp.status_code}: {detail}"
        return resp.json(), None
    except requests.RequestException as exc:
        return None, str(exc)


st.title("🏥 Maternal Mortality Ratio Predictor")
st.caption("LightGBM model · Trained on WHO/UNDP data (1990–2021)")

with st.sidebar:
    st.header("Model Info")
    info, err = call_api(api_url, "GET", "/model-info")
    if info:
        st.success("API connected")
        st.metric("Test R²", f"{info['test_r2']:.4f}")
        st.metric("Test RMSE (log)", f"{info['test_rmse_log']:.4f} dex")
        with st.expander("Best hyperparameters"):
            st.json(info["best_params"])
        with st.expander("Feature list"):
            st.write(info["features"])
    else:
        st.error(f"⚠️ Backend not reachable: {err}")

tab_single, tab_sweep, tab_batch = st.tabs(
    ["🔍 Single Prediction", "📈 Year Sweep", "📋 Upload File"]
)

with tab_single:
    st.subheader("Estimate Maternal Mortality Rate for a region")

    col1, col2, col3 = st.columns(3)
    with col1:
        continent = st.selectbox("Continent", ["Africa", "America", "Asia", "Europe", "Oceania"])
        hemisphere = st.selectbox("Hemisphere", ["Northern Hemisphere", "Southern Hemisphere"])
    with col2:
        hdg = st.selectbox("Human Development Group", ["Low", "Medium", "High", "Very High"])
        undp = st.selectbox("UNDP Region", ["AS", "EAP", "ECA", "LAC", "SA", "SSA"])
    with col3:
        year = st.slider("Year", 1990, 2030, 2021)
        hdi_rank = st.slider("HDI Rank (2021 scale)", 1, 200, 100)

    if st.button("Predict", type="primary"):
        payload = {
            "continent": continent,
            "hemisphere": hemisphere,
            "human_development_group": hdg,
            "undp_region": undp,
            "year": int(year),
            "hdi_rank": float(hdi_rank),
        }
        resp, err = call_api(api_url, "POST", "/predict", payload)
        if err:
            st.error(f"Prediction failed: {err}")
        else:
            mmr = resp["predicted_mmr"]
            risk = resp["risk_level"]
            color = colors.get(risk, "steelblue")

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted MMR", f"{mmr:.1f}", "deaths per 100k")
            c2.metric("log₁₀(MMR)", f"{resp['log10_mmr']:.4f}")
            c3.markdown(
                f"**Risk Level**<br>"
                f"<span style='color:{color}; font-size:1.4rem; font-weight:700'>{risk}</span>",
                unsafe_allow_html=True,
            )

            st.plotly_chart(
                go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=mmr,
                        title={"text": "Predicted MMR (deaths per 100k)"},
                        gauge={
                            "axis": {"range": [0, 2000]},
                            "bar": {"color": color},
                            "steps": [
                                {"range": [0, 20], "color": "#d4f1d4"},
                                {"range": [20, 100], "color": "#d4e8f1"},
                                {"range": [100, 300], "color": "#fff3cd"},
                                {"range": [300, 700], "color": "#fdd9d7"},
                                {"range": [700, 2000], "color": "#f5c6cb"},
                            ],
                        },
                    )
                ).update_layout(height=300),
                use_container_width=True,
            )

with tab_sweep:
    st.subheader("Time Period for Maternal Mortality Ratio")

    col1, col2 = st.columns(2)
    with col1:
        sw_c = st.selectbox("Continent ", ["Africa", "America", "Asia", "Europe", "Oceania"], key="sw_c")
        sw_h = st.selectbox("Hemisphere ", ["Northern Hemisphere", "Southern Hemisphere"], key="sw_h")
        sw_hdg = st.selectbox("Human Development Group ", ["Low", "Medium", "High", "Very High"], key="sw_hdg")
    with col2:
        sw_u = st.selectbox("UNDP Region ", ["AS", "EAP", "ECA", "LAC", "SA", "SSA"], key="sw_u")
        sw_hdi = st.slider("HDI Rank ", 1, 200, 100, key="sw_hdi")
        sw_yr = st.slider("Year range", 1990, 2030, (1990, 2030), key="sw_yr")

    if st.button("Run Sweep", type="primary"):
        years = list(range(sw_yr[0], sw_yr[1] + 1))
        payloads = [
            {
                "continent": sw_c,
                "hemisphere": sw_h,
                "human_development_group": sw_hdg,
                "undp_region": sw_u,
                "year": int(yr),
                "hdi_rank": float(sw_hdi),
            }
            for yr in years
        ]
        results, err = call_api(api_url, "POST", "/predict-batch", payloads)
        if err:
            st.error(f"Sweep failed: {err}")
        else:
            sweep_df = pd.DataFrame(
                {
                    "Year": years,
                    "MMR": [r["predicted_mmr"] for r in results],
                    "Risk": [r["risk_level"] for r in results],
                }
            )
            fig = px.line(
                sweep_df,
                x="Year",
                y="MMR",
                title=f"Predicted MMR ({sw_c} / {sw_hdg} / HDI {sw_hdi})",
                markers=True,
                labels={"MMR": "MMR (deaths per 100k)"},
                template="plotly_white",
            )
            fig.update_traces(line_color="steelblue")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(sweep_df, use_container_width=True)

with tab_batch:
    st.subheader("Upload a CSV file")
    st.markdown(
        "**Required columns** (exact names): "
        "`continent`, `hemisphere`, `human_development_group`, `undp_region`, `year`, `hdi_rank`"
    )

    st.download_button(
        "⬇️ Download template CSV",
        pd.DataFrame(
            [
                {
                    "continent": "Africa",
                    "hemisphere": "Northern Hemisphere",
                    "human_development_group": "Low",
                    "undp_region": "SSA",
                    "year": 2021,
                    "hdi_rank": 170,
                }
            ]
        ).to_csv(index=False),
        "mmr_template.csv",
        "text/csv",
    )

    uploaded = st.file_uploader("Upload your CSV file here", type=["csv"])
    if uploaded:
        input_df = pd.read_csv(uploaded)
        st.write(f"Loaded {len(input_df)} rows:")
        st.dataframe(input_df.head(), use_container_width=True)

        if st.button("Predict", type="primary", key="batch_predict"):
            results, err = call_api(
                api_url, "POST", "/predict-batch", input_df.to_dict(orient="records")
            )
            if err:
                st.error(f"Batch prediction failed: {err}")
            else:
                res_df = pd.DataFrame(results)[["predicted_mmr", "risk_level"]]
                result_df = pd.concat([input_df.reset_index(drop=True), res_df], axis=1)
                st.success(f"✅ {len(result_df)} predictions complete")
                st.dataframe(result_df, use_container_width=True)

                fig_bar = px.bar(
                    result_df.sort_values("predicted_mmr", ascending=False).head(30),
                    x="predicted_mmr",
                    y=result_df.columns[0],
                    orientation="h",
                    color="risk_level",
                    color_discrete_map=colors,
                    title="Top 30 Predicted MMR Values",
                    template="plotly_white",
                )
                st.plotly_chart(fig_bar, use_container_width=True)
                st.download_button(
                    "⬇️ Download results",
                    result_df.to_csv(index=False),
                    "MMR_Predictions.csv",
                    "text/csv",
                )