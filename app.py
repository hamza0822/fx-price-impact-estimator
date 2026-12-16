import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Foreign Exchange Execution Analytics",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --------------------------------------------------
# VISUAL THEME
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 15% 0%, rgba(31,75,110,0.20), transparent 35%),
        radial-gradient(ellipse at 85% 10%, rgba(42,151,190,0.10), transparent 30%),
        #07090e;
    color: #e9edf4;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

h1, h2, h3 {
    color: #f2f4f8 !important;
    letter-spacing: -0.7px;
}

p, label, .stMarkdown {
    color: #b7c1d0;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #151d2a, #0d131e);
    border: 1px solid rgba(69,164,225,0.25);
    border-radius: 13px;
    padding: 19px 20px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.25);
}

[data-testid="stMetricLabel"] {
    color: #9caabd !important;
    font-size: 0.82rem;
}

[data-testid="stMetricValue"] {
    color: #8edfff !important;
    font-family: 'DM Mono', monospace;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    border-bottom: 1px solid #273244;
}

.stTabs [data-baseweb="tab"] {
    background: #111824;
    border: 1px solid #273244;
    border-radius: 9px 9px 0 0;
    padding: 12px 22px;
    color: #aebbd0;
}

.stTabs [aria-selected="true"] {
    background: #1a2637 !important;
    color: #8edfff !important;
    border-bottom: 2px solid #54bfff !important;
}

.stButton > button {
    background: linear-gradient(110deg, #245f9c, #67d5ff);
    color: #11141b;
    border: none;
    border-radius: 9px;
    font-weight: 800;
    padding: 0.65rem 1.3rem;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 7px 22px rgba(58,161,230,0.30);
    color: #080a0e;
}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    background: #121c2b;
    border: 1px solid #34465e;
    border-radius: 8px;
}

.stNumberInput input, .stSelectbox div {
    color: #e9edf4 !important;
}

.panel {
    background: linear-gradient(145deg, rgba(23,32,46,0.95), rgba(12,18,28,0.96));
    border: 1px solid rgba(135,157,185,0.19);
    border-radius: 15px;
    padding: 22px 24px;
    box-shadow: 0 12px 30px rgba(0,0,0,0.22);
    margin-bottom: 14px;
}

.eyebrow {
    color: #66cfff;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.subtle {
    color: #8493a8;
    font-size: 0.84rem;
}


div[data-testid="stDataFrame"] {
    border: 1px solid #2b3748;
    border-radius: 10px;
}

hr {
    border-color: #273244;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

MODEL_PATH = Path("fx_impact_model.pkl")
DATA_PATH = Path("data/eurusd_simulated.csv")

@st.cache_resource
def load_model():
    import model as training_module
    return training_module.model

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
df = load_data()

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
    <div>
        <div style="font-size:2.15rem; font-weight:800; color:#f1f3f7; letter-spacing:-1.5px;">
            FOREIGN EXCHANGE<br><span style="color:#66cfff;">EXECUTION ANALYTICS</span>
        </div>
        <div style="color:#91a0b4; font-size:0.9rem;">
            EUR/USD Price Impact &amp; Execution Intelligence
        </div>
    </div>
    <div style="text-align:right;">
        <div class="eyebrow">MODEL STATUS</div>
        <div style="color:#75d6a0; font-family:'DM Mono'; font-size:0.9rem;">
            ● REGRESSION MODEL LOADED
        </div>
        <div class="subtle">SIMULATED DATA ENVIRONMENT</div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "01  IMPACT ESTIMATOR",
    "02  EXECUTION ANALYSIS",
    "03  MODEL INSIGHTS"
])

# --------------------------------------------------
# SHARED INPUTS
# --------------------------------------------------

with st.sidebar:
    st.markdown("## FOREIGN EXCHANGE EXECUTION ANALYTICS")
    st.caption("Transaction parameters")
    order_size = st.number_input(
        "Order size (USD millions)",
        min_value=1.0, max_value=100.0, value=40.0, step=1.0
    )
    spot_rate = st.number_input(
        "EUR/USD spot rate",
        min_value=0.5, max_value=2.0, value=1.1600,
        step=0.0001, format="%.4f"
    )
    volatility = st.selectbox(
        "Market volatility", ["Low", "Medium", "High"], index=2
    )
    spread = st.number_input(
        "Bid-ask spread (pips)",
        min_value=0.1, max_value=3.0, value=1.0, step=0.1
    )
    session = st.selectbox(
        "Trading session", ["London", "New York", "Asia"]
    )
    st.caption("Changes to these inputs update the analysis.")

# Main-page inputs
with tab1:
    st.markdown('<div class="eyebrow">01 / TRANSACTION ANALYSIS</div>', unsafe_allow_html=True)
    st.title("Price Impact Estimator")
    st.markdown(
        '<p style="color:#9eafc3; margin:0 0 1.35rem 0; padding:0; border:0; background:transparent;">Estimate the potential adverse price impact of a hypothetical EUR/USD spot transaction.</p>',
        unsafe_allow_html=True
    )

    left, right = st.columns([0.85, 1.5], gap="large")

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### Transaction parameters")
        st.caption("Adjust the inputs to evaluate a hypothetical order.")

        order_size = st.number_input(
            "Order size (USD millions)",
            min_value=1.0, max_value=100.0, value=40.0, step=1.0,
            key="main_size"
        )
        spot_rate = st.number_input(
            "EUR/USD spot rate",
            min_value=0.5, max_value=2.0, value=1.1600,
            step=0.0001, format="%.4f", key="main_spot"
        )
        volatility = st.selectbox(
            "Market volatility", ["Low", "Medium", "High"],
            index=2, key="main_vol"
        )
        spread = st.number_input(
            "Bid-ask spread (pips)",
            min_value=0.1, max_value=3.0, value=1.0,
            step=0.1, key="main_spread"
        )
        session = st.selectbox(
            "Trading session", ["London", "New York", "Asia"],
            key="main_session"
        )
        st.markdown("</div>", unsafe_allow_html=True)

    inputs = pd.DataFrame([{
        "order_size_usd_m": order_size,
        "volatility": volatility,
        "spread_pips": spread,
        "session": session
    }])

    impact = max(float(model.predict(inputs)[0]), 0.01)
    eur_notional = (order_size * 1_000_000) / spot_rate
    pip_value = eur_notional * 0.0001
    estimated_cost = impact * pip_value

    with right:
        st.markdown('<div class="eyebrow">MODEL OUTPUT / EURUSD</div>', unsafe_allow_html=True)
        st.markdown("### Estimated execution impact")
        m1, m2 = st.columns(2)
        m1.metric("Predicted impact", f"{impact:.3f} pips")
        m2.metric("Estimated adverse cost", f"${estimated_cost:,.2f}")

        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("#### Transaction profile")
        st.write(f"**Notional:** ${order_size:.1f} million")
        st.write(f"**Market conditions:** {volatility} volatility")
        st.write(f"**Trading session:** {session}")
        st.write(f"**Bid-ask spread:** {spread:.1f} pips")
        st.write(f"**Spot rate:** {spot_rate:.4f}")
        st.markdown("</div>", unsafe_allow_html=True)

        st.caption(
            "The estimated dollar cost represents modeled price impact only. "
            "It excludes the initial bid-ask spread, commissions, and other execution costs."
        )

    st.markdown("---")
    st.markdown('<div class="eyebrow">THREE-DIMENSIONAL REGRESSION MODEL</div>', unsafe_allow_html=True)
    st.subheader("How order size and volatility influence price impact")
    st.caption(
        f"Predictions across order sizes and volatility levels, holding spread at "
        f"{spread:.1f} pips and session at {session}."
    )

    sizes = np.linspace(1, 100, 55)
    vol_levels = ["Low", "Medium", "High"]
    z_values = []

    # Obtain predictions from the existing regression model
    for vol in vol_levels:
        grid = pd.DataFrame({
            "order_size_usd_m": sizes,
            "volatility": [vol] * len(sizes),
            "spread_pips": [spread] * len(sizes),
            "session": [session] * len(sizes)
        })
        z_values.append(model.predict(grid))

    # Interpolate between the three categorical volatility levels
    # for a visually smooth surface. The model itself is unchanged.
    z_values = np.array(z_values)
    vol_axis = np.linspace(0, 2, 55)
    smooth_z = np.vstack([
        np.interp(vol_axis, [0, 1, 2], z_values[:, i])
        for i in range(len(sizes))
    ]).T

    surface = go.Figure()

    surface.add_trace(go.Surface(
        x=sizes,
        y=vol_axis,
        z=smooth_z,
        colorscale=[
            [0.00, "#101b45"],
            [0.25, "#174f91"],
            [0.50, "#167eae"],
            [0.75, "#48c5e8"],
            [1.00, "#e2f5ff"]
        ],
        opacity=0.94,
        showscale=True,
        colorbar=dict(
            title=dict(text="Impact<br>(pips)", font=dict(color="#b9d8ee")),
            tickfont=dict(color="#b9d8ee"),
            bgcolor="rgba(5,10,20,0.5)",
            outlinecolor="#315a83"
        ),
        contours=dict(
            z=dict(
                show=True,
                usecolormap=False,
                color="#b9eaff",
                width=1,
                project_z=True
            )
        ),
        hovertemplate=(
            "Order size: $%{x:.1f}M"
            "<br>Volatility index: %{y:.2f}"
            "<br>Impact: %{z:.3f} pips<extra></extra>"
        )
    ))

    surface.update_layout(
        height=610,
        uirevision="fx-impact-surface",
        dragmode="turntable",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#b9cbe0", family="DM Mono"),
        scene=dict(
            bgcolor="#070b15",
            aspectratio=dict(x=1.65, y=0.85, z=0.8),
            xaxis=dict(
                title="ORDER SIZE / USD MILLIONS",
                color="#83c9ef",
                gridcolor="rgba(70,145,205,0.22)",
                zerolinecolor="#315b83",
                backgroundcolor="#080f1c",
                showbackground=True
            ),
            yaxis=dict(
                title="VOLATILITY LEVEL",
                color="#83c9ef",
                tickvals=[0, 1, 2],
                ticktext=["LOW", "MEDIUM", "HIGH"],
                gridcolor="rgba(70,145,205,0.22)",
                zerolinecolor="#315b83",
                backgroundcolor="#080f1c",
                showbackground=True
            ),
            zaxis=dict(
                title="PREDICTED IMPACT / PIPS",
                color="#83c9ef",
                gridcolor="rgba(70,145,205,0.22)",
                zerolinecolor="#315b83",
                backgroundcolor="#080f1c",
                showbackground=True
            ),
            camera=dict(eye=dict(x=1.65, y=1.7, z=1.15), projection=dict(type="perspective")),
        ),
        margin=dict(l=0, r=0, t=15, b=0)
    )

    st.plotly_chart(
        surface,
        use_container_width=True,
        config={
            "staticPlot": False,
            "displayModeBar": False,
            "scrollZoom": False
        },
    )

# --------------------------------------------------
# EXECUTION ANALYSIS
# --------------------------------------------------

with tab2:
    st.markdown('<div class="eyebrow">02 / EXECUTION OPTIMIZATION</div>', unsafe_allow_html=True)
    st.title("Execution Strategy Analysis")
    st.write("Compare the modeled cost of executing an order immediately versus dividing it into smaller child orders.")

    delay_cost = st.number_input(
        "Assumed delay cost per additional order ($)",
        min_value=0.0, max_value=5000.0, value=150.0, step=25.0
    )
    st.caption("This is an illustrative assumption representing the potential cost of waiting between child orders. It is not measured market data.")

    strategies = [1, 2, 4, 8]
    results = []

    for n in strategies:
        child_order_size = order_size / n
        child_inputs = pd.DataFrame([{
            "order_size_usd_m": child_order_size,
            "volatility": volatility,
            "spread_pips": spread,
            "session": session
        }])
        child_impact = max(float(model.predict(child_inputs)[0]), 0.01)

        # Simplified model: child-order impact is applied to full parent notional.
        impact_cost = child_impact * pip_value
        delay_estimate = (n - 1) * delay_cost
        total_cost = impact_cost + delay_estimate

        results.append({
            "Execution strategy": "All at once" if n == 1 else f"{n} equal orders",
            "Number of orders": n,
            "Impact per child (pips)": round(child_impact, 3),
            "Estimated impact cost ($)": round(impact_cost, 2),
            "Estimated delay cost ($)": round(delay_estimate, 2),
            "Estimated total cost ($)": round(total_cost, 2)
        })

    results_df = pd.DataFrame(results)
    best = results_df.loc[results_df["Estimated total cost ($)"].idxmin()]

    st.markdown("---")
    st.subheader("Strategy cost comparison")

    chart = go.Figure()
    chart.add_trace(go.Bar(
        x=results_df["Execution strategy"],
        y=results_df["Estimated impact cost ($)"],
        name="Impact cost",
        marker_color="#35c6d8"
    ))
    chart.add_trace(go.Bar(
        x=results_df["Execution strategy"],
        y=results_df["Estimated delay cost ($)"],
        name="Assumed delay cost",
        marker_color="#ef8b62"
    ))
    chart.update_layout(
        barmode="stack",
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0b111c",
        font=dict(color="#c6d0df"),
        yaxis=dict(title="Estimated cost (USD)", gridcolor="#263448"),
        xaxis=dict(title="Execution strategy"),
        legend=dict(orientation="h", y=1.12, font=dict(color="#e1e8f0")),
        margin=dict(l=10, r=10, t=30, b=10)
    )
    st.plotly_chart(chart, use_container_width=True, config={"displaylogo": False, "responsive": True})

    st.subheader("Strategy results")
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">MODEL-BASED RECOMMENDATION</div>', unsafe_allow_html=True)
    st.markdown(
        f"<h2 style='color:#8edfff !important;'>{best['Execution strategy']}</h2>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"Lowest estimated total cost under the current assumptions: "
        f"**${best['Estimated total cost ($)']:,.2f}**."
    )
    st.markdown("</div>", unsafe_allow_html=True)

    st.caption(
        "Simplified decision model: the regression estimates impact for an individual child order. "
        "That estimate is applied to the full parent notional, and an assumed delay cost is added "
        "for each additional child order. This is an illustrative decision model, not a validated execution algorithm."
    )

# --------------------------------------------------
# MODEL INSIGHTS
# --------------------------------------------------

with tab3:
    st.markdown('<div class="eyebrow">03 / MODEL DIAGNOSTICS</div>', unsafe_allow_html=True)
    st.title("Model Insights")
    st.write("Explore the regression model, its predictive performance, and the simulated observations used for training.")

    X = df[[
        "order_size_usd_m", "volatility", "spread_pips", "session"
    ]]
    y = df["price_impact_pips"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    a, b, c = st.columns(3)
    a.metric("Mean absolute error", f"{mae:.4f} pips")
    b.metric("R-squared", f"{r2:.4f}")
    c.metric("Simulated observations", f"{len(df):,}")

    st.markdown("---")
    st.subheader("Actual versus predicted impact")

    scatter = go.Figure()
    scatter.add_trace(go.Scatter(
        x=y_test,
        y=predictions,
        mode="markers",
        name="Test observations",
        marker=dict(color="#65b8e8", size=7, opacity=0.65)
    ))
    low = min(float(y_test.min()), float(predictions.min()))
    high = max(float(y_test.max()), float(predictions.max()))
    scatter.add_trace(go.Scatter(
        x=[low, high],
        y=[low, high],
        mode="lines",
        name="Perfect prediction",
        line=dict(color="#b5a2ff", dash="dash")
    ))
    scatter.update_layout(
        height=430,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0b111c",
        font=dict(color="#c6d0df"),
        xaxis=dict(title="Actual impact (pips)", gridcolor="#263448"),
        yaxis=dict(title="Predicted impact (pips)", gridcolor="#263448"),
        legend=dict(orientation="h", y=1.12)
    )
    st.plotly_chart(scatter, use_container_width=True, config={"displaylogo": False, "responsive": True})

    st.subheader("Model methodology")
    st.markdown("""
    <div class="panel">
        <div class="eyebrow">REGRESSION PIPELINE</div>
        <h3>Multiple Linear Regression</h3>
        <p>The model estimates price impact using four transaction characteristics:</p>
        <ul>
            <li>Order size, measured in USD millions</li>
            <li>Market volatility: Low, Medium, or High</li>
            <li>Bid-ask spread, measured in pips</li>
            <li>Trading session: London, New York, or Asia</li>
        </ul>
        <p>Categorical variables are converted using one-hot encoding. The dataset is divided into 80% training observations and 20% testing observations.</p>
        <p><b>MAE</b> measures the average absolute prediction error. <b>R-squared</b> measures the proportion of variation in the test outcomes explained by the model.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Dataset preview")
    st.caption("The observations below are simulated, not actual bank execution records.")
    st.dataframe(df.head(12), use_container_width=True, hide_index=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")
st.markdown("""
<div style="display:flex; justify-content:space-between; flex-wrap:wrap; gap:10px;">
    <div class="subtle">FOREIGN EXCHANGE EXECUTION ANALYTICS / EXECUTION INTELLIGENCE</div>
    <div class="subtle">EDUCATIONAL PROTOTYPE · SIMULATED TRANSACTION DATA</div>
</div>
""", unsafe_allow_html=True)
