"""Streamlit UI for the local, URL-only PhishGuard AI model."""

from pathlib import Path
import sys
from typing import Optional

import streamlit as st


APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.modeling import (  # noqa: E402
    DEFAULT_ARTIFACT_PATH,
    DEFAULT_DATASET_PATH,
    load_or_train_model,
    predict_url,
)


st.set_page_config(
    page_title="PhishGuard AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }
    .stApp {
        background: #0b1726;
        color: #eaf1f5;
    }
    .block-container {
        max-width: 1180px;
        padding: 1.25rem 2rem 2.5rem;
    }
    header[data-testid="stHeader"] {
        background: #0b1726;
    }
    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #26384a;
        padding: 0.15rem 0 1rem;
        margin-bottom: 1rem;
    }
    .brand {
        display: flex;
        align-items: baseline;
        gap: 0.7rem;
        min-width: 0;
    }
    .brand-name {
        color: #f6f2e8;
        font-size: 1.45rem;
        font-weight: 780;
        letter-spacing: -0.035em;
    }
    .phase {
        color: #83d9ed;
        border: 1px solid #315c6b;
        border-radius: 4px;
        padding: 0.16rem 0.42rem;
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .offline {
        color: #b9c8d3;
        font-size: 0.78rem;
        white-space: nowrap;
    }
    .offline-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #83d9ed;
        margin-right: 0.42rem;
        box-shadow: 0 0 10px rgba(131, 217, 237, 0.55);
    }
    .surface {
        background: #f4f0e6;
        color: #182431;
        border: 1px solid #ded8ca;
        border-radius: 8px;
        box-shadow: 0 12px 34px rgba(3, 11, 18, 0.18);
    }
    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1px;
        overflow: hidden;
        margin-bottom: 1rem;
    }
    .metric {
        background: #f4f0e6;
        min-height: 98px;
        padding: 0.9rem 1.05rem 0.8rem;
        border-right: 1px solid #ded8ca;
    }
    .metric:last-child { border-right: 0; }
    .metric-label {
        color: #66727c;
        font-size: 0.71rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .metric-value {
        color: #172533;
        font-size: 1.72rem;
        line-height: 1.15;
        font-weight: 790;
        margin: 0.38rem 0 0.22rem;
        font-variant-numeric: tabular-nums;
    }
    .metric-note {
        color: #7a847f;
        font-size: 0.68rem;
    }
    .panel {
        background: #f4f0e6;
        color: #182431;
        border: 1px solid #ded8ca;
        border-radius: 8px;
        padding: 1.15rem;
    }
    .panel-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.8rem;
    }
    .panel-title {
        color: #263645;
        font-size: 0.76rem;
        font-weight: 820;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .panel-index {
        color: #9a8f79;
        font-family: "Courier New", monospace;
        font-size: 0.68rem;
    }
    .analyze-label {
        color: #56636d;
        font-size: 0.75rem;
        font-weight: 750;
        margin-bottom: 0.42rem;
    }
    .prediction {
        border-left: 4px solid #91a0a8;
        background: #ebe7dc;
        border-radius: 4px;
        padding: 0.9rem 1rem;
        margin: 0.85rem 0 0.7rem;
    }
    .prediction.phishing {
        border-left-color: #b93c32;
        background: #f1dfda;
    }
    .prediction.legitimate {
        border-left-color: #377c72;
        background: #dde8e3;
    }
    .prediction-state {
        font-size: 1.28rem;
        font-weight: 820;
        letter-spacing: -0.02em;
    }
    .prediction.phishing .prediction-state { color: #9e3028; }
    .prediction.legitimate .prediction-state { color: #28685e; }
    .prob-row {
        display: grid;
        grid-template-columns: 88px 1fr 58px;
        align-items: center;
        gap: 0.6rem;
        margin-top: 0.58rem;
        color: #46545f;
        font-size: 0.78rem;
    }
    .prob-track {
        height: 7px;
        border-radius: 2px;
        background: #d5d0c4;
        overflow: hidden;
    }
    .prob-fill {
        height: 100%;
        background: #91a0a8;
    }
    .prob-fill.phishing { background: #b93c32; }
    .prob-fill.legitimate { background: #377c72; }
    .prob-value {
        text-align: right;
        font-weight: 800;
        font-variant-numeric: tabular-nums;
    }
    .caveat {
        color: #69757e;
        font-size: 0.72rem;
        line-height: 1.45;
        margin-top: 0.65rem;
    }
    .status-neutral {
        color: #63717a;
        background: #ece8dd;
        border: 1px dashed #c9c2b2;
        border-radius: 4px;
        padding: 1.05rem;
        margin-top: 0.85rem;
        text-align: center;
        font-size: 0.78rem;
    }
    .evidence-grid {
        display: grid;
        grid-template-columns: 1.15fr 0.85fr;
        gap: 1px;
        background: #ded8ca;
        border: 1px solid #ded8ca;
        border-radius: 8px;
        overflow: hidden;
    }
    .evidence-card {
        background: #f4f0e6;
        color: #182431;
        padding: 1rem 1.15rem;
        min-height: 220px;
    }
    .matrix-wrap {
        display: grid;
        grid-template-columns: 42px 1fr;
        gap: 0.5rem;
        margin-top: 0.9rem;
    }
    .matrix-axis-y {
        writing-mode: vertical-rl;
        transform: rotate(180deg);
        text-align: center;
        color: #78838a;
        font-size: 0.64rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .matrix-main {
        min-width: 0;
    }
    .matrix-axis-x {
        color: #78838a;
        font-size: 0.64rem;
        letter-spacing: 0.06em;
        text-align: center;
        text-transform: uppercase;
        margin-bottom: 0.38rem;
    }
    .matrix {
        display: grid;
        grid-template-columns: 78px repeat(2, minmax(75px, 1fr));
        gap: 5px;
        align-items: stretch;
    }
    .matrix-label {
        color: #66727c;
        font-size: 0.68rem;
        font-weight: 750;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        padding-right: 0.25rem;
    }
    .matrix-col-label {
        color: #66727c;
        font-size: 0.66rem;
        text-align: center;
        margin-bottom: 0.2rem;
    }
    .matrix-cell {
        min-height: 68px;
        border-radius: 4px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        font-variant-numeric: tabular-nums;
    }
    .matrix-cell.correct { background: #d8e5df; color: #315e53; }
    .matrix-cell.error { background: #ecd8d3; color: #965147; }
    .matrix-count {
        font-size: 1.32rem;
        font-weight: 830;
    }
    .matrix-caption {
        color: #7b858b;
        font-size: 0.62rem;
        margin-top: 0.08rem;
    }
    .auc-line {
        display: flex;
        align-items: flex-end;
        gap: 0.4rem;
        margin: 1.15rem 0 0.5rem;
    }
    .auc-value {
        color: #172533;
        font-size: 2.3rem;
        line-height: 1;
        font-weight: 820;
        font-variant-numeric: tabular-nums;
    }
    .auc-label {
        color: #69767f;
        font-size: 0.72rem;
        padding-bottom: 0.12rem;
    }
    .roc-track {
        height: 8px;
        background: #ddd7cb;
        border-radius: 2px;
        overflow: hidden;
    }
    .roc-fill {
        height: 100%;
        background: #405d70;
    }
    .footer {
        color: #91a1ad;
        border-top: 1px solid #26384a;
        margin-top: 1.15rem;
        padding-top: 0.75rem;
        display: flex;
        justify-content: space-between;
        gap: 1rem;
        font-size: 0.68rem;
    }

    div[data-testid="stTextInput"] input {
        background: #fffdf7;
        color: #172533;
        border: 1px solid #c9c4b7;
        border-radius: 5px;
        min-height: 44px;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #3e7e90;
        box-shadow: 0 0 0 2px rgba(62, 126, 144, 0.14);
    }
    div[data-testid="stTextInput"] label {
        display: none;
    }
    button[kind="primary"], div[data-testid="stFormSubmitButton"] button {
        background: #214657;
        color: #f7fafb;
        border: 1px solid #214657;
        border-radius: 5px;
        min-height: 44px;
        font-weight: 780;
    }
    button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] button:hover {
        background: #2c5a6c;
        border-color: #83d9ed;
        color: #fff;
    }
    div[data-testid="stAlert"] {
        border-radius: 5px;
    }

    @media (max-width: 760px) {
        .block-container { padding: 0.75rem 0.8rem 1.5rem; }
        .topbar { align-items: flex-start; }
        .brand-name { font-size: 1.22rem; }
        .offline { font-size: 0.68rem; }
        .metric-grid { grid-template-columns: repeat(2, 1fr); }
        .metric:nth-child(2) { border-right: 0; }
        .metric:nth-child(-n+2) { border-bottom: 1px solid #ded8ca; }
        .metric { min-height: 88px; padding: 0.75rem; }
        .metric-value { font-size: 1.45rem; }
        .evidence-grid { grid-template-columns: 1fr; }
        .matrix { grid-template-columns: 66px repeat(2, minmax(70px, 1fr)); }
        .footer { flex-direction: column; gap: 0.35rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def format_metric(value: float) -> str:
    return f"{value * 100:.1f}%"


@st.cache_resource(show_spinner=False)
def get_model_bundle():
    return load_or_train_model(
        csv_path=DEFAULT_DATASET_PATH,
        artifact_path=DEFAULT_ARTIFACT_PATH,
    )


st.markdown(
    """
    <div class="topbar">
      <div class="brand">
        <span class="brand-name">PhishGuard AI</span>
        <span class="phase">Phase 2</span>
      </div>
      <div class="offline"><span class="offline-dot"></span>Local / offline analysis</div>
    </div>
    """,
    unsafe_allow_html=True,
)

bundle = None
model_error: Optional[Exception] = None
try:
    bundle = get_model_bundle()
except (OSError, ValueError, RuntimeError, ImportError) as exc:
    model_error = exc

if model_error is not None:
    st.error(f"Model unavailable: {model_error}")
    st.caption(
        "No metrics are shown because the local dataset or model could not be loaded."
    )
else:
    metrics = bundle.metrics
    accuracy = float(metrics["accuracy"])
    recall = float(metrics["phishing_recall"])
    precision = float(metrics["phishing_precision"])
    test_rows = int(bundle.test_rows)

    st.markdown(
        f"""
        <div class="surface metric-grid" role="group" aria-label="Held-out dataset metrics">
          <div class="metric">
            <div class="metric-label">Accuracy</div>
            <div class="metric-value">{format_metric(accuracy)}</div>
            <div class="metric-note">Held-out dataset</div>
          </div>
          <div class="metric">
            <div class="metric-label">Phishing recall</div>
            <div class="metric-value">{format_metric(recall)}</div>
            <div class="metric-note">Malicious cases caught</div>
          </div>
          <div class="metric">
            <div class="metric-label">Phishing precision</div>
            <div class="metric-value">{format_metric(precision)}</div>
            <div class="metric-note">Alerts confirmed</div>
          </div>
          <div class="metric">
            <div class="metric-label">Test samples</div>
            <div class="metric-value">{test_rows:,}</div>
            <div class="metric-note">Held-out records</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

left, right = st.columns([1.15, 0.85], gap="medium")

with left:
    st.markdown(
        """
        <div class="panel">
          <div class="panel-head">
            <span class="panel-title">URL analysis</span>
            <span class="panel-index">INPUT / 01</span>
          </div>
        """,
        unsafe_allow_html=True,
    )
    with st.form("url-analysis", clear_on_submit=False):
        url_value = st.text_input(
            "URL",
            key="url_input",
            placeholder="example.com/login",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Analyze URL", use_container_width=True)
    st.caption(
        "If you omit the scheme, the app assumes https://. "
        "Enter http:// explicitly when needed."
    )

    if submitted:
        if not url_value or not url_value.strip():
            st.error("Enter a URL to analyze.")
        elif bundle is None:
            st.error("Prediction unavailable because the model could not be loaded.")
        else:
            try:
                prediction = predict_url(url_value, bundle)
            except ValueError as exc:
                st.error(f"Invalid URL: {exc}")
            else:
                state = prediction.label.lower()
                result_title = (
                    "Likely phishing"
                    if prediction.label == "Phishing"
                    else "Likely legitimate"
                )
                phishing = prediction.phishing_probability
                legitimate = prediction.legitimate_probability
                st.markdown(
                    f"""
                    <div class="prediction {state}">
                      <div class="prediction-state">{result_title}</div>
                      <div class="prob-row">
                        <span>Phishing</span>
                        <div class="prob-track"><div class="prob-fill phishing" style="width:{phishing:.1%}"></div></div>
                        <span class="prob-value">{format_percent(phishing)}</span>
                      </div>
                      <div class="prob-row">
                        <span>Legitimate</span>
                        <div class="prob-track"><div class="prob-fill legitimate" style="width:{legitimate:.1%}"></div></div>
                        <span class="prob-value">{format_percent(legitimate)}</span>
                      </div>
                    </div>
                    <div class="caveat">Estimate from URL text only. This is not a safety guarantee and does not mean the page was visited.</div>
                    """,
                    unsafe_allow_html=True,
                )
    elif bundle is not None:
        st.markdown(
            '<div class="status-neutral">Enter a URL above to generate an estimate.</div>',
            unsafe_allow_html=True,
        )

    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown(
        """
        <div class="panel">
          <div class="panel-head">
            <span class="panel-title">Run context</span>
            <span class="panel-index">SYSTEM / 02</span>
          </div>
          <div class="caveat" style="margin-top:0">
            <strong>Offline mode</strong><br>
            Submitted text is parsed locally. No DNS lookup, page request, redirect follow, or URL visit occurs.
          </div>
          <div class="caveat">
            <strong>Feature scope</strong><br>
            URL length, host structure, scheme, symbols, path, and query text only.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if bundle is not None:
    cm = metrics.get("confusion_matrix")
    roc_auc = float(metrics["roc_auc"])

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="panel-head" style="margin:0.2rem 0 0.65rem">
          <span class="panel-title" style="color:#cbd7df">Model evidence</span>
          <span class="panel-index" style="color:#718798">HELD-OUT / 03</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if isinstance(cm, list) and len(cm) == 2 and all(len(row) == 2 for row in cm):
        matrix_html = f"""
        <div class="matrix-wrap">
          <div class="matrix-axis-y">Actual class</div>
          <div class="matrix-main">
            <div class="matrix-axis-x">Predicted class</div>
            <div class="matrix">
              <div></div>
              <div class="matrix-col-label">Phishing</div>
              <div class="matrix-col-label">Legitimate</div>
              <div class="matrix-label">Phishing</div>
              <div class="matrix-cell correct"><span class="matrix-count">{int(cm[0][0]):,}</span><span class="matrix-caption">correct</span></div>
              <div class="matrix-cell error"><span class="matrix-count">{int(cm[0][1]):,}</span><span class="matrix-caption">missed</span></div>
              <div class="matrix-label">Legitimate</div>
              <div class="matrix-cell error"><span class="matrix-count">{int(cm[1][0]):,}</span><span class="matrix-caption">false alert</span></div>
              <div class="matrix-cell correct"><span class="matrix-count">{int(cm[1][1]):,}</span><span class="matrix-caption">correct</span></div>
            </div>
          </div>
        </div>
        """
    else:
        matrix_html = (
            '<div class="status-neutral">Confusion matrix unavailable '
            "for this model.</div>"
        )

    st.markdown(
        f"""
        <div class="evidence-grid">
          <div class="evidence-card">
            <div class="panel-title">Confusion matrix</div>
            {matrix_html}
          </div>
          <div class="evidence-card">
            <div class="panel-title">ROC-AUC</div>
            <div class="auc-line">
              <span class="auc-value">{roc_auc:.3f}</span>
              <span class="auc-label">phishing class</span>
            </div>
            <div class="roc-track">
              <div class="roc-fill" style="width:{max(0.0, min(1.0, roc_auc)):.1%}"></div>
            </div>
            <div class="caveat">Measured on the held-out test partition. Higher indicates better class ranking.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="footer">
      <span>Dataset: PhiUSIIL Phishing URL Dataset · held-out model metrics</span>
      <span>No submitted URL is contacted or visited.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
