import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import pandas as pd
import html
import textwrap
from datetime import datetime

from agents.market_data_agent import get_market_data
from agents.technical_agent import technical_agent
from agents.risk_agent import risk_agent
from agents.news_agent import news_agent
from analysis_engine.master_analysis import run_full_analysis
from analysis_engine.important_zone_visualizer import create_important_zone_chart


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Trading Intelligence AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# PROFESSIONAL DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>
.stApp {
    background: #080D18;
    color: #E8EDF7;
}
[data-testid="stSidebar"] {
    background: #0D1525;
    border-right: 1px solid #202D42;
}
.block-container {
    max-width: 1700px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
h1, h2, h3 {
    color: #F1F5F9 !important;
    letter-spacing: -0.5px;
}
p, label, span {
    color: #AAB8CC;
}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #142139, #101A2D);
    border: 1px solid #263752;
    padding: 17px;
    border-radius: 13px;
}
div[data-testid="stMetricLabel"] {
    color: #9FB0C8 !important;
}
div[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}
.stButton button {
    background: #1677D2;
    color: white;
    border: 1px solid #2589E7;
    border-radius: 9px;
    font-weight: 600;
    min-height: 42px;
}
.stButton button:hover {
    background: #2589E7;
    color: white;
}
.stSelectbox div[data-baseweb="select"] > div {
    background: #142139;
    border-color: #263752;
}
div[data-testid="stTabs"] button {
    color: #AAB8CC;
}
hr {
    border-color: #263752;
}
[data-testid="stExpander"] {
    background: #101A2D;
    border: 1px solid #263752;
    border-radius: 10px;
}
.terminal-header {
    background: linear-gradient(110deg, #14243C, #101A2D);
    border: 1px solid #263752;
    border-radius: 14px;
    padding: 22px;
    margin-bottom: 18px;
}
.terminal-subtitle {
    color: #8296B4;
    font-size: 13px;
}
.status-online {
    color: #4ADE80;
    font-weight: bold;
}
.section-label {
    color: #7187A5;
    font-size: 11px;
    font-weight: bold;
    letter-spacing: 1.5px;
}
.zone-card {
    background: #121F33;
    border: 1px solid #263752;
    padding: 14px;
    border-radius: 10px;
    margin-bottom: 10px;
}
.footer {
    color: #657892;
    font-size: 12px;
    text-align: center;
    padding: 18px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# CONSTANTS
# =========================================================

MARKET_SYMBOLS = {
    "EUR/USD": "FX:EURUSD",
    "GBP/JPY": "FX:GBPJPY",
    "XAU/USD": "OANDA:XAUUSD"
}

TIMEFRAMES = {
    "1 Minute": "1",
    "5 Minutes": "5",
    "15 Minutes": "15",
    "30 Minutes": "30",
    "1 Hour": "60",
    "4 Hours": "240",
    "1 Day": "1D"
}


# =========================================================
# HELPERS
# =========================================================

def prepare_data(df):
    """Normalize market OHLC data for chart and analysis."""
    if df is None or df.empty:
        return pd.DataFrame()

    data = df.copy()
    required = ["Open", "High", "Low", "Close"]

    if not all(col in data.columns for col in required):
        return pd.DataFrame()

    data = data.dropna(subset=required).reset_index()

    if "Date" not in data.columns:
        first_col = data.columns[0]
        data.rename(columns={first_col: "Date"}, inplace=True)

    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data = data.dropna(subset=["Date"])

    for col in required:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return data.dropna(subset=required).reset_index(drop=True)


# =========================================================
# BASIC SMC DETECTION FOR OVERVIEW
# =========================================================

def detect_smc(data, left=3, right=3, lookback=20):
    df = prepare_data(data)

    result = {
        "bos": [],
        "order_blocks": [],
        "zones": []
    }

    if len(df) < left + right + 5:
        return result

    last_high = None
    last_low = None
    high_broken = False
    low_broken = False

    for i in range(left + right, len(df)):
        pivot_index = i - right
        start = pivot_index - left
        end = pivot_index + right + 1
        window = df.iloc[start:end]

        pivot_high = df.loc[pivot_index, "High"]
        pivot_low = df.loc[pivot_index, "Low"]

        if (
            pivot_high == window["High"].max()
            and (window["High"] == pivot_high).sum() == 1
        ):
            last_high = pivot_high
            high_broken = False
            result["zones"].append({
                "type": "SUPPLY",
                "time": df.loc[pivot_index, "Date"],
                "top": float(df.loc[pivot_index, "High"]),
                "bottom": float(df.loc[pivot_index, "Low"])
            })

        if (
            pivot_low == window["Low"].min()
            and (window["Low"] == pivot_low).sum() == 1
        ):
            last_low = pivot_low
            low_broken = False
            result["zones"].append({
                "type": "DEMAND",
                "time": df.loc[pivot_index, "Date"],
                "top": float(df.loc[pivot_index, "High"]),
                "bottom": float(df.loc[pivot_index, "Low"])
            })

        close = df.loc[i, "Close"]
        event_type = None
        broken_level = None

        if last_high is not None and not high_broken and close > last_high:
            event_type = "BULLISH BOS"
            broken_level = last_high
            high_broken = True
        elif last_low is not None and not low_broken and close < last_low:
            event_type = "BEARISH BOS"
            broken_level = last_low
            low_broken = True

        if event_type:
            result["bos"].append({
                "type": event_type,
                "time": df.loc[i, "Date"],
                "level": float(broken_level)
            })

            start_search = max(0, i - lookback)

            for j in range(i - 1, start_search - 1, -1):
                candle = df.iloc[j]
                bullish = candle["Close"] > candle["Open"]
                bearish = candle["Close"] < candle["Open"]

                if event_type == "BULLISH BOS" and bearish:
                    result["order_blocks"].append({
                        "type": "BULLISH OB",
                        "time": candle["Date"],
                        "top": float(candle["High"]),
                        "bottom": float(candle["Low"])
                    })
                    break

                if event_type == "BEARISH BOS" and bullish:
                    result["order_blocks"].append({
                        "type": "BEARISH OB",
                        "time": candle["Date"],
                        "top": float(candle["High"]),
                        "bottom": float(candle["Low"])
                    })
                    break

    return result


# =========================================================
# OVERVIEW CHART
# =========================================================

def create_smc_chart(data, market, analysis):
    df = prepare_data(data)
    if df.empty:
        return None

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df["Date"],
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=df["Close"],
        name="Price",
        increasing_line_color="#22C55E",
        decreasing_line_color="#EF4444"
    ))

    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["EMA20"], name="EMA 20",
        line=dict(color="#FBBF24", width=1.5)
    ))

    fig.add_trace(go.Scatter(
        x=df["Date"], y=df["EMA50"], name="EMA 50",
        line=dict(color="#A78BFA", width=1.5)
    ))

    last_date = df["Date"].iloc[-1]

    for block in analysis.get("order_blocks", []):
        color = (
            "rgba(34,197,94,0.15)"
            if block.get("type") == "BULLISH OB"
            else "rgba(239,68,68,0.15)"
        )
        fig.add_shape(
            type="rect",
            x0=block["time"], x1=last_date,
            y0=block["bottom"], y1=block["top"],
            fillcolor=color, line=dict(width=1), layer="below"
        )

    for zone in analysis.get("zones", []):
        color = (
            "rgba(239,68,68,0.12)"
            if zone.get("type") == "SUPPLY"
            else "rgba(59,130,246,0.12)"
        )
        fig.add_shape(
            type="rect",
            x0=zone["time"], x1=last_date,
            y0=zone["bottom"], y1=zone["top"],
            fillcolor=color, line=dict(width=1), layer="below"
        )

    for event in analysis.get("bos", []):
        bullish = event.get("type") == "BULLISH BOS"
        color = "#22C55E" if bullish else "#EF4444"
        fig.add_annotation(
            x=event["time"],
            y=event["level"],
            text=event["type"],
            showarrow=True,
            arrowhead=2,
            arrowcolor=color,
            font=dict(color=color, size=10)
        )

    fig.update_layout(
        title=dict(text=f"{market} | AI SMART MONEY CHART", font=dict(size=17)),
        template="plotly_dark",
        paper_bgcolor="#101A2D",
        plot_bgcolor="#101A2D",
        font=dict(color="#DCE6F1"),
        height=680,
        margin=dict(l=15, r=15, t=65, b=25),
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", y=1.08, x=0),
        xaxis=dict(showgrid=False, rangeslider=dict(visible=False)),
        yaxis=dict(gridcolor="#263752", side="right")
    )
    return fig


# =========================================================
# TRADINGVIEW EMBED - FULL SCREEN
# =========================================================

def tradingview_chart(symbol, interval):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <style>
            html, body {{
                margin: 0;
                padding: 0;
                width: 100%;
                height: 100%;
                overflow: hidden;
                background: #080D18;
            }}
            #tv_chart {{
                width: 100%;
                height: 100%;
            }}
            #fullscreenBtn {{
                position: absolute;
                top: 12px;
                right: 20px;
                z-index: 9999;
                padding: 9px 15px;
                background: #1677D2;
                color: white;
                border: 1px solid #2589E7;
                border-radius: 7px;
                font-size: 13px;
                font-weight: bold;
                cursor: pointer;
            }}
            #fullscreenBtn:hover {{
                background: #2589E7;
            }}
        </style>
    </head>
    <body>
        <button id="fullscreenBtn" onclick="toggleFullscreen()">
            ⛶ Full Screen
        </button>

        <div id="tv_chart"></div>

        <script src="https://s3.tradingview.com/tv.js"></script>
        <script>
            new TradingView.widget({{
                "autosize": true,
                "symbol": "{symbol}",
                "interval": "{interval}",
                "timezone": "Asia/Kolkata",
                "theme": "dark",
                "style": "1",
                "locale": "en",
                "enable_publishing": false,
                "allow_symbol_change": true,
                "container_id": "tv_chart",
                "hide_side_toolbar": false,
                "withdateranges": true,
                "details": true,
                "calendar": false,
                "hotlist": false,
                "save_image": true,
                "support_host": "https://www.tradingview.com"
            }});

            function toggleFullscreen() {{
                const page = document.documentElement;

                if (!document.fullscreenElement) {{
                    if (page.requestFullscreen) {{
                        page.requestFullscreen().then(() => {{
                            window.dispatchEvent(new Event("resize"));
                        }}).catch(error => {{
                            console.log("Fullscreen unavailable:", error);
                        }});
                    }}
                }} else {{
                    document.exitFullscreen();
                }}
            }}

            document.addEventListener("fullscreenchange", function() {{
                const button = document.getElementById("fullscreenBtn");

                button.innerText = document.fullscreenElement
                    ? "✕ Exit Full Screen"
                    : "⛶ Full Screen";

                setTimeout(() => {{
                    window.dispatchEvent(new Event("resize"));
                }}, 300);
            }});
        </script>
    </body>
    </html>
    """

    components.html(
        html_code,
        height=750,
        scrolling=False
    )


# =========================================================
# SESSION STATE
# =========================================================

if "market_data" not in st.session_state:
    st.session_state.market_data = None

if "news" not in st.session_state:
    st.session_state.news = {}

if "updated" not in st.session_state:
    st.session_state.updated = None

if "refresh_error" not in st.session_state:
    st.session_state.refresh_error = None

if "virtual_balance" not in st.session_state:
    st.session_state.virtual_balance = 10000.0

if "virtual_trades" not in st.session_state:
    st.session_state.virtual_trades = []


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("## 📊 TRADING AI")
    st.caption("INTELLIGENCE TERMINAL")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "AI Chart Analysis",
            "TradingView Terminal",
            "Technical Analysis",
            "Risk Monitor",
            "News Intelligence",
            "Paper Trading"
        ],
        label_visibility="collapsed"
    )

    st.divider()
    st.markdown(
        '<p class="section-label">DATA CONTROL</p>',
        unsafe_allow_html=True
    )

    if st.button("↻ REFRESH ALL DATA", use_container_width=True):
        with st.spinner("Collecting market intelligence..."):
            try:
                market_data_result = get_market_data()
                news_results = news_agent()

                st.session_state.market_data = market_data_result
                st.session_state.news = news_results or {}
                st.session_state.updated = datetime.now().strftime(
                    "%d %b %Y | %H:%M:%S"
                )
                st.session_state.refresh_error = None

            except Exception as error:
                st.session_state.refresh_error = str(error)

    st.divider()
    st.markdown(
        '<p class="status-online">● SYSTEM READY</p>',
        unsafe_allow_html=True
    )
    st.caption("Python Research Engine")
    st.caption("Educational / Paper-Only Mode")
    st.divider()

    if st.session_state.updated:
        st.caption("Last refresh")
        st.caption(st.session_state.updated)


# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="terminal-header">
    <div class="section-label">AI MARKET RESEARCH PLATFORM</div>
    <h1 style="margin-bottom:4px;">TRADING INTELLIGENCE AI</h1>
    <div class="terminal-subtitle">
        Multi-Agent Research • Technical Intelligence • Smart Money Concepts
    </div>
</div>
""", unsafe_allow_html=True)

if st.session_state.refresh_error:
    st.error(st.session_state.refresh_error)

if st.session_state.market_data is None:
    st.info(
        "Market data abhi load nahi hua. "
        "Sidebar mein REFRESH ALL DATA par click karo."
    )
    st.stop()


# =========================================================
# PROCESS DATA AND AGENTS
# =========================================================

market_data = st.session_state.market_data or {}
news_results = st.session_state.news or {}
results = {}

for market, raw_data in market_data.items():
    try:
        data = prepare_data(raw_data)
        if data.empty:
            continue

        technical = technical_agent(raw_data)
        risk = risk_agent(raw_data)
        smc = detect_smc(raw_data)
        market_news = news_results.get(market, [])

        results[market] = {
            "data": raw_data,
            "technical": technical,
            "risk": risk,
            "smc": smc,
            "news": market_news
        }

    except Exception as error:
        st.warning(f"{market} analysis issue: {error}")

if not results:
    st.error("No usable market data available.")
    st.stop()

available = list(results.keys())


# =========================================================
# WORKSPACE HEADER
# =========================================================

top_col1, top_col2 = st.columns([3, 1])

with top_col1:
    st.markdown(
        '<p class="section-label">CURRENT WORKSPACE</p>',
        unsafe_allow_html=True
    )
    st.markdown(f"### {page}")

with top_col2:
    st.markdown(
        '<p style="text-align:right;color:#4ADE80;">'
        '● RESEARCH ACTIVE</p>',
        unsafe_allow_html=True
    )

st.divider()


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":
    st.subheader("Market Overview")
    cols = st.columns(3)

    for i, market in enumerate(available[:3]):
        item = results[market]
        technical = item["technical"]

        with cols[i]:
            if isinstance(technical, dict) and "error" not in technical:
                st.metric(
                    market,
                    str(technical.get("price", "N/A")),
                    str(technical.get("trend", "Unknown"))
                )
            else:
                st.metric(market, "Unavailable", "No analysis")

    st.divider()

    selected_market = st.selectbox(
        "Market Performance",
        available,
        key="overview_market"
    )

    item = results[selected_market]
    analysis = item["smc"]

    fig = create_smc_chart(item["data"], selected_market, analysis)

    if fig is not None:
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("AI Intelligence Summary")
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("BOS Events", len(analysis["bos"]))
    c2.metric("Order Blocks", len(analysis["order_blocks"]))

    supply_count = sum(
        1 for zone in analysis["zones"]
        if zone["type"] == "SUPPLY"
    )
    demand_count = sum(
        1 for zone in analysis["zones"]
        if zone["type"] == "DEMAND"
    )

    c3.metric("Supply Zones", supply_count)
    c4.metric("Demand Zones", demand_count)


# =========================================================
# AI CHART ANALYSIS - IMPORTANT ZONE INTELLIGENCE
# =========================================================

elif page == "AI Chart Analysis":
    st.subheader("AI Smart Money Analysis")

    selected_market = st.selectbox(
        "Select AI Analysis Market",
        available,
        key="smc_market"
    )

    df = results[selected_market]["data"]

    max_zones = st.slider(
        "Maximum Important Zones",
        min_value=1,
        max_value=20,
        value=8
    )

    try:
        with st.spinner(
            "Master AI Engine is analyzing important market zones..."
        ):
            analysis = run_full_analysis(df)

            fig, important_zones = create_important_zone_chart(
                df=df,
                analysis=analysis,
                market=selected_market,
                max_zones=max_zones
            )

        if fig is not None:
            st.success("Important Zone Analysis Completed")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Chart data unavailable.")

        st.divider()
        st.subheader("Smart Money Intelligence")

        bos_count = len(analysis.get("bos", []))
        ob_count = len(analysis.get("order_blocks", []))
        sd_count = len(
            analysis.get("supply_demand", analysis.get("zones", []))
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("BOS Events", bos_count)
        c2.metric("Order Blocks", ob_count)
        c3.metric("Supply/Demand Zones", sd_count)

        st.divider()
        st.subheader("Important Zones Ranking")

        if not important_zones.empty:
            st.dataframe(
                important_zones,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No valid important zones found.")

        st.divider()
        st.subheader("Market Participation Research")
        st.caption(
            "Historical price interaction research — "
            "not a live count of traders or orders."
        )

        if not important_zones.empty:
            top_zone = important_zones.iloc[0]

            st.markdown("### Most Relevant Historical Zone")
            st.write("**Zone Type:**", top_zone["Zone Type"])
            st.write("**Upper Price:**", top_zone["Upper Price"])
            st.write("**Lower Price:**", top_zone["Lower Price"])
            st.write(
                "**Research Score:**",
                str(top_zone["Research Score"]) + "/100"
            )
            st.write(
                "**Historical Retests:**",
                top_zone["Historical Retests"]
            )

            st.info(
                "This zone ranks highest under the current historical "
                "relevance model. It does not confirm that more traders "
                "are entering here or predict a future price reaction."
            )

            st.markdown("### Zone-wise Research")

            for _, zone in important_zones.iterrows():
                with st.expander(
                    str(zone["Zone Type"]) +
                    " | Score: " +
                    str(zone["Research Score"])
                ):
                    st.write(
                        "Price Range:",
                        zone["Lower Price"],
                        "-",
                        zone["Upper Price"]
                    )
                    st.write(
                        "Historical Retests:",
                        zone["Historical Retests"]
                    )
                    st.write("Created At:", zone["Created At"])
        else:
            st.info(
                "There are not enough valid zones "
                "for historical interaction research."
            )

        with st.expander("Full Master Analysis Output"):
            st.write(analysis)

    except Exception as error:
        st.error(f"Important Zone Analysis Error: {error}")
        st.exception(error)


# =========================================================
# TRADINGVIEW TERMINAL
# =========================================================

elif page == "TradingView Terminal":
    st.subheader("TradingView Interactive Terminal")

    col1, col2 = st.columns(2)

    with col1:
        selected_market = st.selectbox(
            "Select Market",
            list(MARKET_SYMBOLS.keys()),
            key="tv_market"
        )

    with col2:
        timeframe = st.selectbox(
            "Select Timeframe",
            list(TIMEFRAMES.keys()),
            index=2,
            key="tv_timeframe"
        )

    st.divider()
    st.markdown(f"### {selected_market}")

    tradingview_chart(
        MARKET_SYMBOLS[selected_market],
        TIMEFRAMES[timeframe]
    )

    st.info(
        "TradingView uses its own market data source. "
        "Custom Python SMC analysis is available in AI Chart Analysis. "
        "This terminal is for chart research and educational use."
    )


# =========================================================
# TECHNICAL ANALYSIS
# =========================================================

elif page == "Technical Analysis":
    st.subheader("Technical Intelligence")

    selected_market = st.selectbox(
        "Select Market",
        available,
        key="technical_market"
    )

    technical = results[selected_market]["technical"]

    if isinstance(technical, dict) and "error" not in technical:
        c1, c2, c3 = st.columns(3)
        c1.metric("Trend", str(technical.get("trend", "N/A")))
        c2.metric("EMA 20", str(technical.get("ema20", "N/A")))
        c3.metric("EMA 50", str(technical.get("ema50", "N/A")))

        c1, c2, c3 = st.columns(3)
        c1.metric("FVG", str(technical.get("fvg", "N/A")))
        c2.metric("Liquidity", str(technical.get("liquidity", "N/A")))
        c3.metric("Price", str(technical.get("price", "N/A")))
    else:
        st.warning("Technical analysis unavailable.")

    with st.expander("Full Technical Agent Output"):
        st.json(technical)


# =========================================================
# RISK MONITOR
# =========================================================

elif page == "Risk Monitor":
    st.subheader("Market Risk Monitor")

    selected_market = st.selectbox(
        "Select Market",
        available,
        key="risk_market"
    )

    risk = results[selected_market]["risk"]

    if not isinstance(risk, dict) or risk.get("status") != "OK":
        st.warning("Risk data unavailable.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk Level", risk.get("risk_level", "N/A"))
        c2.metric("ATR", risk.get("atr", "N/A"))
        c3.metric("ATR %", risk.get("atr_percent", "N/A"))

        c1, c2, c3 = st.columns(3)
        c1.metric("Volatility", risk.get("volatility", "N/A"))
        c2.metric(
            "Historical Drawdown",
            str(risk.get("max_drawdown", "N/A")) + "%"
        )
        c3.metric("Volatility Ratio", risk.get("volatility_ratio", "N/A"))

        with st.expander("Risk Calculation Details"):
            st.json(risk)


# =========================================================
# PROFESSIONAL NEWS INTELLIGENCE
# =========================================================

elif page == "News Intelligence":
    st.subheader("Global Market News Intelligence")
    st.caption("Economic News Analysis | Market Sentiment | Event Impact")

    selected_market = st.selectbox(
        "Select Market",
        available,
        key="news_market"
    )

    news = results[selected_market]["news"]

    # Backward-compatible handling if an agent returns a wrapper dictionary.
    if isinstance(news, dict):
        news = news.get("articles", [])

    if not news:
        st.info("No news available. Click REFRESH ALL DATA to fetch the latest feed.")
    else:
        # =================================================
        # MARKET NEWS OVERVIEW
        # =================================================
        bullish_count = sum(
            1 for article in news
            if article.get("bias") == "POTENTIALLY BULLISH"
        )
        bearish_count = sum(
            1 for article in news
            if article.get("bias") == "POTENTIALLY BEARISH"
        )
        neutral_count = len(news) - bullish_count - bearish_count
        high_impact_count = sum(
            1 for article in news
            if article.get("impact") == "HIGH"
        )

        confidence_values = []
        for article in news:
            try:
                confidence_values.append(
                    max(0, min(100, float(article.get("confidence", 0))))
                )
            except (TypeError, ValueError):
                continue

        average_confidence = (
            round(sum(confidence_values) / len(confidence_values))
            if confidence_values else 0
        )

        if bullish_count > bearish_count:
            overall_bias = "BULLISH NEWS LEAN"
        elif bearish_count > bullish_count:
            overall_bias = "BEARISH NEWS LEAN"
        else:
            overall_bias = "MIXED / NEUTRAL"

        st.divider()
        st.markdown("### Market News Overview")

        metric_cols = st.columns(4)
        metric_cols[0].metric("Total News", len(news))
        metric_cols[1].metric("High Impact", high_impact_count)
        metric_cols[2].metric("Avg. Confidence", f"{average_confidence}/100")
        metric_cols[3].metric("Neutral / Unclear", neutral_count)

        if overall_bias == "BULLISH NEWS LEAN":
            st.success(overall_bias)
        elif overall_bias == "BEARISH NEWS LEAN":
            st.error(overall_bias)
        else:
            st.info(overall_bias)

        st.caption(
            "News bias is a headline-based heuristic, not a price prediction. "
            "Confidence is not a calibrated probability of market movement."
        )
        st.divider()

        # =================================================
        # NEWS FILTERS
        # =================================================
        st.markdown("### News Feed")
        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:
            bias_filter = st.selectbox(
                "Filter by Bias",
                [
                    "All",
                    "POTENTIALLY BULLISH",
                    "POTENTIALLY BEARISH",
                    "NEUTRAL / MIXED",
                    "NEUTRAL / UNCLEAR"
                ],
                key="news_bias_filter"
            )

        with filter_col2:
            impact_filter = st.selectbox(
                "Filter by Impact",
                ["All", "HIGH", "MEDIUM", "LOW"],
                key="news_impact_filter"
            )

        filtered_news = []
        for article in news:
            article_bias = article.get("bias", "NEUTRAL / UNCLEAR")
            article_impact = article.get("impact", "UNKNOWN")

            # Old-format articles remain visible under All filters.
            if bias_filter != "All" and article_bias != bias_filter:
                continue
            if impact_filter != "All" and article_impact != impact_filter:
                continue
            filtered_news.append(article)

        st.caption(f"Showing {len(filtered_news)} of {len(news)} articles")

        # =================================================
        # NEWS CARDS
        # =================================================
        for index, article in enumerate(filtered_news):
            headline = html.escape(str(article.get("headline", "No headline")))
            bias = str(article.get("bias", "NEUTRAL / UNCLEAR"))
            classification = str(article.get("classification", "UNCLASSIFIED"))
            impact = str(article.get("impact", "UNKNOWN"))
            event = str(article.get("event", "General Economic News"))
            freshness = str(article.get("freshness", "Unknown"))
            date = html.escape(str(article.get("date", "Date unavailable")))
            source = html.escape(str(article.get("source", "Unknown source")))
            reasons = article.get("reasons", [])

            try:
                confidence = max(0, min(100, int(float(article.get("confidence", 0)))))
            except (TypeError, ValueError):
                confidence = 0

            if bias == "POTENTIALLY BULLISH":
                bias_color = "#22c55e"
            elif bias == "POTENTIALLY BEARISH":
                bias_color = "#ef4444"
            else:
                bias_color = "#94a3b8"

            if impact == "HIGH":
                impact_color = "#ef4444"
            elif impact == "MEDIUM":
                impact_color = "#f59e0b"
            else:
                impact_color = "#22c55e"

            safe_bias = html.escape(bias)
            safe_impact = html.escape(impact)
            safe_event = html.escape(event)
            safe_freshness = html.escape(freshness)
            safe_market = html.escape(str(selected_market))

            # dedent prevents Streamlit from interpreting the HTML as a code block.
            news_card_html = textwrap.dedent(f"""                <div style="background:#111c30;border:1px solid #263954;border-radius:12px;padding:18px;margin:14px 0 8px 0;">
                    <div style="color:#94a3b8;font-size:11px;letter-spacing:1px;margin-bottom:10px;">
                        NEWS REPORT #{index + 1} &nbsp; | &nbsp; {safe_market}
                    </div>
                    <div style="color:#f1f5f9;font-size:17px;font-weight:700;line-height:1.5;">
                        {headline}
                    </div>
                    <hr style="border:0;border-top:1px solid #263954;margin:15px 0;">
                    <div style="display:flex;flex-wrap:wrap;gap:9px;">
                        <span style="background:#17283c;color:{bias_color};padding:7px 10px;border-radius:6px;font-size:12px;font-weight:700;">{safe_bias}</span>
                        <span style="background:#17283c;color:{impact_color};padding:7px 10px;border-radius:6px;font-size:12px;font-weight:700;">IMPACT: {safe_impact}</span>
                        <span style="background:#17283c;color:#93c5fd;padding:7px 10px;border-radius:6px;font-size:12px;">{safe_event}</span>
                        <span style="background:#17283c;color:#cbd5e1;padding:7px 10px;border-radius:6px;font-size:12px;">{safe_freshness}</span>
                    </div>
                    <div style="color:#cbd5e1;font-size:13px;margin-top:15px;">Confidence Score: <b>{confidence}/100</b></div>
                    <div style="background:#263954;height:7px;border-radius:10px;margin-top:7px;overflow:hidden;">
                        <div style="background:#38bdf8;width:{confidence}%;height:7px;border-radius:10px;"></div>
                    </div>
                    <div style="color:#94a3b8;font-size:12px;margin-top:13px;">
                        Source: {source}<br>Published: {date}
                    </div>
                </div>
            """).strip()

            st.markdown(news_card_html, unsafe_allow_html=True)

            with st.expander("View News Analysis Details"):
                st.write("Classification:", classification)
                st.write("Market:", selected_market)
                st.write("Event:", event)
                st.write("Impact:", impact)
                st.write("Freshness:", freshness)
                st.write("Heuristic Score:", article.get("score", "N/A"))
                st.markdown("**Analysis Reasons**")

                if reasons:
                    for reason in reasons:
                        st.write("•", reason)
                else:
                    st.info("No specific directional reason detected.")

                st.caption(
                    "This is automated headline classification. It does not "
                    "verify the full article, market expectations, or actual price reaction."
                )

            link = article.get("link")
            if link and str(link).startswith(("https://", "http://")):
                st.link_button(
                    "Read Full Article",
                    link,
                    key=f"news_link_{selected_market}_{index}"
                )

        if not filtered_news:
            st.info("No articles match the selected filters.")


# =========================================================
# PAPER TRADING - VIRTUAL SIMULATION ONLY
# =========================================================

elif page == "Paper Trading":
    st.subheader("Virtual Paper Trading Workspace")

    st.info(
        "Educational simulation only. This section does not connect "
        "to a live broker and does not place real orders."
    )

    c1, c2 = st.columns(2)
    c1.metric(
        "Virtual Balance",
        f"${st.session_state.virtual_balance:,.2f}"
    )
    c2.metric(
        "Open Virtual Trades",
        len(st.session_state.virtual_trades)
    )

    st.divider()
    st.markdown("### Open Virtual Position")

    with st.form("paper_trade_form"):
        market = st.selectbox("Market", available)
        direction = st.selectbox("Direction", ["BUY", "SELL"])

        entry = st.number_input(
            "Entry Price",
            min_value=0.000001,
            value=1.0,
            format="%.6f"
        )

        quantity = st.number_input(
            "Virtual Quantity",
            min_value=0.01,
            value=1.0
        )

        submitted = st.form_submit_button("Open Virtual Trade")

        if submitted:
            st.session_state.virtual_trades.append({
                "market": market,
                "direction": direction,
                "entry": entry,
                "quantity": quantity
            })
            st.success("Virtual position opened.")
            st.rerun()

    st.divider()
    st.markdown("### Open Positions")

    if st.session_state.virtual_trades:
        for i, trade in enumerate(st.session_state.virtual_trades):
            with st.expander(
                f"{trade['market']} | {trade['direction']}"
            ):
                st.write("Entry:", trade["entry"])
                st.write("Quantity:", trade["quantity"])

                exit_price = st.number_input(
                    "Virtual Exit Price",
                    min_value=0.000001,
                    value=float(trade["entry"]),
                    format="%.6f",
                    key=f"exit_{i}"
                )

                if st.button("Close Virtual Position", key=f"close_{i}"):
                    if trade["direction"] == "BUY":
                        pnl = (
                            exit_price - trade["entry"]
                        ) * trade["quantity"]
                    else:
                        pnl = (
                            trade["entry"] - exit_price
                        ) * trade["quantity"]

                    st.session_state.virtual_balance += pnl
                    st.session_state.virtual_trades.pop(i)

                    st.success(f"Virtual P/L: {pnl:.4f}")
                    st.rerun()
    else:
        st.info("No open virtual positions.")


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    TRADING INTELLIGENCE AI<br>
    Educational Market Research • Paper-Only Simulation<br>
    No Live Broker Execution
</div>
""", unsafe_allow_html=True)
