"""
ForexAI Vision: USD/JPY & JPY/USD 5-6時間後 Pips予測アプリケーション
Streamlit Web Dashboard with Multi-Factor Intelligence (Chart, FedWatch, News, AI Engine).
"""
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from data_fetcher import fetch_pair_data, PAIR_CONFIG
from technical import compute_technical_indicators, find_support_resistance, get_advanced_technical_summary
from fedwatch_fetcher import fetch_fedwatch_analysis
from news_fetcher import fetch_latest_fx_news
from treasury_fetcher import fetch_treasury_analysis
from brain_engine import compute_pips_prediction, generate_llm_insight
from intervention_analyzer import (
    fetch_imm_intervention_bundle,
    evaluate_intervention_probability,
    generate_intervention_ai_report,
)

# 1. Page Configuration
st.set_page_config(
    page_title="ForexAI Vision - 5〜6時間後 Pips予測システム",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for dark fintech terminal theme
st.markdown("""
<style>
    /* Dark Theme Base */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
    }
    
    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #131b2e 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px 22px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.4);
    }
    
    .metric-title {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 6px;
    }
    
    .metric-value {
        color: #f8fafc;
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    
    /* Main Prediction Hero Card */
    .hero-card {
        background: linear-gradient(145deg, #0f172a 0%, #1e1b4b 100%);
        border: 2px solid #6366f1;
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 8px 32px rgba(99, 102, 241, 0.25);
    }
    
    .hero-direction {
        font-size: 2.2rem;
        font-weight: 800;
        margin: 8px 0;
    }
    
    .pips-badge {
        display: inline-block;
        padding: 6px 14px;
        border-radius: 8px;
        font-size: 1.3rem;
        font-weight: 700;
    }
    
    .badge-bullish {
        background-color: rgba(16, 185, 129, 0.2);
        color: #10b981;
        border: 1px solid #10b981;
    }
    
    .badge-bearish {
        background-color: rgba(239, 68, 68, 0.2);
        color: #ef4444;
        border: 1px solid #ef4444;
    }
    
    .badge-neutral {
        background-color: rgba(245, 158, 11, 0.2);
        color: #f59e0b;
        border: 1px solid #f59e0b;
    }
    
    /* News & Info Cards */
    .news-card {
        background-color: #111827;
        border-left: 4px solid #6366f1;
        padding: 12px 16px;
        margin-bottom: 10px;
        border-radius: 4px;
    }
    
    .news-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #f1f5f9;
        text-decoration: none;
    }
    .news-title:hover {
        color: #818cf8;
    }

    .tech-box {
        background: #111827;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 14px;
    }
</style>
""", unsafe_allow_html=True)

# 2. Sidebar Controls
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/bullish.png", width=64)
    st.title("ForexAI Vision")
    st.caption("リアルタイム 5〜6時間後 Pips推論システム")
    st.markdown("---")
    
    pair_selection = st.selectbox(
        "💱 通貨ペア選択",
        options=["USD/JPY", "JPY/USD"],
        index=0,
        help="日本のFXで一般的なドル円は『USD/JPY』です。1円あたりの米ドルを見たい場合は『JPY/USD』を選択してください。"
    )
    
    target_hours = st.slider(
        "⏱️ 予測対象ホライズン",
        min_value=5.0,
        max_value=6.0,
        value=5.5,
        step=0.5,
        format="%.1f 時間後",
        help="何時間後の価格とPips変動幅を推定するか指定します。"
    )
    
    st.markdown("---")
    st.subheader("🤖 AI頭脳 (Gemini API)")
    gemini_key = st.text_input(
        "Gemini API キー (任意)",
        type="password",
        value="",
        placeholder="AIzaSy...",
        help="入力するとGemini 2.5によるディープなFXマクロレポートが生成されます。空欄でも内蔵のハイブリッドAIエンジンが完全機能します。"
    )
    
    st.markdown("---")
    refresh_button = st.button("🔄 最新データを取得・再推論", use_container_width=True, type="primary")
    now_jst_init = datetime.now(ZoneInfo('Asia/Tokyo'))
    st.caption(f"起動/分析時刻: {now_jst_init.strftime('%Y-%m-%d %H:%M:%S JST')}")
    st.info("💡 米国長短金利・米国債推移・一目均衡表・ADX・FedWatchをリアルタイム統合推論中")


# 3. Data Ingestion & Brain Computation
@st.cache_data(ttl=90)  # Cache raw market fetch for 90 seconds
def load_raw_market_data(pair: str):
    df, summary = fetch_pair_data(pair=pair, period='1mo', interval='1h')
    df = compute_technical_indicators(df)
    sr_levels = find_support_resistance(df)
    fedwatch = fetch_fedwatch_analysis()
    news_items, news_summary = fetch_latest_fx_news(limit=12)
    treasury = fetch_treasury_analysis(period='6mo')
    return df, summary, sr_levels, fedwatch, news_items, news_summary, treasury


@st.cache_data(ttl=1800)  # Cache weekly IMM / historical intervention bundle for 30 minutes
def load_imm_intervention_data():
    return fetch_imm_intervention_bundle()


if refresh_button:
    st.cache_data.clear()
    st.session_state.pop("intervention_ai_cache", None)

with st.spinner("最新為替レート、米国長短金利・米国債推移、FedWatch、高度テクニカルを統合し、AI頭脳で推論中..."):
    try:
        df, summary, sr_levels, fedwatch, news_items, news_summary, treasury = load_raw_market_data(pair_selection)
        
        # 起動時点（現時点）の日本時間を確実に基準として5〜6時間後をリアルタイム推論
        now_jst = datetime.now(ZoneInfo('Asia/Tokyo'))
        pred = compute_pips_prediction(
            df=df,
            summary=summary,
            fedwatch=fedwatch,
            news_summary=news_summary,
            target_hours=target_hours,
            pair=pair_selection,
            base_time=now_jst,
            treasury=treasury
        )
    except Exception as e:
        st.error(f"データ取得中にエラーが発生しました: {e}")
        st.stop()


# 4. Top Header & Real-time Rate Cards
col_h1, col_h2, col_h3, col_h4 = st.columns([1.5, 1, 1, 1.2])

with col_h1:
    pair_cfg = PAIR_CONFIG[pair_selection]
    st.markdown(f"### {pair_cfg['label']}")
    st.caption(f"ティッカー: `{summary['ticker']}` | {pair_cfg['description']}")

with col_h2:
    st.metric(
        label="現在レート (リアルタイム)",
        value=f"{summary['current_price']:.{summary['decimal_places']}f}",
        delta=f"{summary['change_pips']:+.1f} Pips ({summary['pct_change']:+.2f}%)"
    )

with col_h3:
    st.metric(
        label="24h レンジ",
        value=f"{summary['high_24h']:.{summary['decimal_places']}f}",
        delta=f"安値: {summary['low_24h']:.{summary['decimal_places']}f}",
        delta_color="off"
    )

with col_h4:
    st.metric(
        label=f"🎯 予想時刻 ({target_hours}h後)",
        value=pred['target_time'].strftime('%H:%M JST'),
        delta=f"現在: {pred['base_time'].strftime('%H:%M JST')}",
        delta_color="off"
    )

st.markdown("<br>", unsafe_allow_html=True)


# 5. HERO PREDICTION CARD (5-6時間後の推定Pips・方向・信頼度)
p_delta = pred['estimated_pips_delta']
badge_class = "badge-bullish" if pred['direction'] == 'UP' else ("badge-bearish" if pred['direction'] == 'DOWN' else "badge-neutral")

st.markdown(f"""
<div class="hero-card">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
        <div>
            <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 6px;">
                <span style="background: rgba(99, 102, 241, 0.25); border: 1px solid #6366f1; padding: 3px 10px; border-radius: 6px; font-size: 0.85rem; color: #c7d2fe; font-weight: 600;">
                    ⏱️ 起動/分析時点: {pred['base_time_str']}
                </span>
                <span style="color: #818cf8; font-weight: bold;">➡️</span>
                <span style="background: rgba(16, 185, 129, 0.25); border: 1px solid #10b981; padding: 3px 10px; border-radius: 6px; font-size: 0.85rem; color: #a7f3d0; font-weight: 700;">
                    🎯 予想時刻: {pred['target_time_str']} ({target_hours}時間後)
                </span>
            </div>
            <div class="hero-direction" style="color: {pred['direction_color']};">
                {pred['direction_arrow']} {pred['direction_label']}
            </div>
        </div>
        <div style="text-align: right;">
            <span class="pips-badge {badge_class}">
                予想変動量: {p_delta:+.1f} Pips
            </span>
            <div style="color: #94a3b8; font-size: 0.9rem; margin-top: 6px;">
                想定幅: {pred['min_pips_delta']:+.1f} 〜 {pred['max_pips_delta']:+.1f} Pips
            </div>
        </div>
    </div>
    <hr style="border-color: rgba(99, 102, 241, 0.3); margin: 16px 0;">
    <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px;">
        <div>
            <div class="metric-title">🎯 予想ターゲット価格</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: #38bdf8;">
                {pred['target_price']:.{summary['decimal_places']}f}
            </div>
            <div style="font-size: 0.8rem; color: #94a3b8;">
                上限 {pred['target_price_upper']:.{summary['decimal_places']}f} / 下限 {pred['target_price_lower']:.{summary['decimal_places']}f}
            </div>
        </div>
        <div>
            <div class="metric-title">🔒 モデル信頼度</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: #a855f7;">
                {pred['confidence_pct']}%
            </div>
            <div style="font-size: 0.8rem; color: #94a3b8;">
                米国債金利・高度テクニカル・Fedの一致度
            </div>
        </div>
        <div>
            <div class="metric-title">⚡ 推奨スタンス</div>
            <div style="font-size: 1.3rem; font-weight: 700; color: #facc15;">
                {pred['recommended_action']}
            </div>
            <div style="font-size: 0.8rem; color: #94a3b8;">
                TP目安: +{pred['take_profit_pips']} Pips / SL目安: -{pred['stop_loss_pips']} Pips
            </div>
        </div>
        <div>
            <div class="metric-title">📊 5-6h 想定ボラティリティ</div>
            <div style="font-size: 1.5rem; font-weight: 700; color: #34d399;">
                ±{pred['expected_volatility_pips']:.1f} Pips
            </div>
            <div style="font-size: 0.8rem; color: #94a3b8;">
                1h-ATR({df['ATR14'].iloc[-1]:.{summary['decimal_places']}f}) 時間拡散モデル
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


# 6. Interactive Chart Section with 5-6h Prediction Cone
st.markdown("### 📈 チャート分析 & 5〜6時間後 予測コーン投影 (土日休場スキップ連動)")

# Filter bars for clean chart view (last 80 bars)
plot_df = df.iloc[-80:].copy()

# Detect missing bars (weekends and market holidays) to eliminate gaps and connect lines seamlessly
full_range = pd.date_range(start=plot_df.index[0], end=plot_df.index[-1], freq='1h')
missing_times = full_range.difference(plot_df.index)
break_values = missing_times.strftime('%Y-%m-%d %H:%M:%S').tolist()
rangebreaks_cfg = [dict(values=break_values, dvalue=3600*1000)] if len(break_values) > 0 else []

col_ctrl1, col_ctrl2 = st.columns([2, 1])
with col_ctrl1:
    chart_overlays = st.multiselect(
        "📊 チャート重ね合わせ指標",
        options=["一目均衡表 (雲・基準線)", "ボリンジャーバンド (±2σ)", "移動平均線 (SMA20/50)"],
        default=["一目均衡表 (雲・基準線)", "移動平均線 (SMA20/50)"],
        help="チャート上に表示したいテクニカル指標を選択できます。"
    )
with col_ctrl2:
    sub_indicator = st.radio(
        "📉 下段オシレーター選択",
        options=["RSI (14)", "Slow Stochastics", "MACD"],
        horizontal=True,
        index=0
    )

sub_title_2 = f"オシレーター: {sub_indicator}"
fig = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    row_heights=[0.74, 0.26],
    subplot_titles=(f"{pair_selection} 1時間足 (ローソク足 + 連続推移 + 予測コーン)", sub_title_2)
)

# Candlestick
fig.add_trace(
    go.Candlestick(
        x=plot_df.index,
        open=plot_df['Open'],
        high=plot_df['High'],
        low=plot_df['Low'],
        close=plot_df['Close'],
        name='OHLC',
        increasing_line_color='#26a69a',
        decreasing_line_color='#ef5350'
    ),
    row=1, col=1
)

# Ichimoku Cloud Overlay
if "一目均衡表 (雲・基準線)" in chart_overlays:
    if 'Ichimoku_SpanA' in plot_df.columns and 'Ichimoku_SpanB' in plot_df.columns:
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df['Ichimoku_SpanA'],
                line=dict(color='rgba(16, 185, 129, 0.4)', width=1),
                name='先行スパンA'
            ),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df.index,
                y=plot_df['Ichimoku_SpanB'],
                line=dict(color='rgba(239, 68, 68, 0.4)', width=1),
                fill='tonexty',
                fillcolor='rgba(99, 102, 241, 0.12)',
                name='一目 雲'
            ),
            row=1, col=1
        )
    if 'Ichimoku_Kijun' in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df['Ichimoku_Kijun'], line=dict(color='#fb923c', width=1.3), name='一目 基準線'),
            row=1, col=1
        )
    if 'Ichimoku_Tenkan' in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df['Ichimoku_Tenkan'], line=dict(color='#38bdf8', width=1.1, dash='dot'), name='一目 転換線'),
            row=1, col=1
        )

# Moving Averages Overlay
if "移動平均線 (SMA20/50)" in chart_overlays:
    if 'SMA20' in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['SMA20'], line=dict(color='#38bdf8', width=1.5), name='SMA 20'), row=1, col=1)
    if 'SMA50' in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['SMA50'], line=dict(color='#f59e0b', width=1.5), name='SMA 50'), row=1, col=1)

# Bollinger Bands Overlay
if "ボリンジャーバンド (±2σ)" in chart_overlays:
    if 'BB_Upper2' in plot_df.columns:
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['BB_Upper2'], line=dict(color='rgba(148, 163, 184, 0.45)', width=1, dash='dot'), name='BB +2σ'), row=1, col=1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df['BB_Lower2'], line=dict(color='rgba(148, 163, 184, 0.45)', width=1, dash='dot'), name='BB -2σ'), row=1, col=1)

# Future Prediction Cone (Projection into 5.5 hours future from CURRENT LAUNCH TIME)
last_candle_time = plot_df.index[-1]
cone_start_time = pred['base_time'].replace(tzinfo=None)

# Safety check: if weekend / closed market (gap > 12 hours from last confirmed bar),
# anchor prediction cone cleanly to last confirmed candle to avoid weekend gap
time_since_last_bar = (cone_start_time - last_candle_time).total_seconds() / 3600
if time_since_last_bar > 12 or cone_start_time < last_candle_time:
    cone_start_time = last_candle_time

cone_end_time = cone_start_time + pd.Timedelta(hours=target_hours)
future_times = [cone_start_time, cone_end_time]

# Connect last confirmed candle to current real-time price if gap exists during active trading
if cone_start_time > last_candle_time:
    fig.add_trace(
        go.Scatter(
            x=[last_candle_time, cone_start_time],
            y=[plot_df['Close'].iloc[-1], summary['current_price']],
            mode='lines+markers',
            line=dict(color='#38bdf8', width=1.5, dash='dot'),
            marker=dict(size=[0, 7], color='#38bdf8'),
            name="リアルタイム現在値"
        ),
        row=1, col=1
    )

# Center target line (from launch time to target time)
fig.add_trace(
    go.Scatter(
        x=future_times,
        y=[summary['current_price'], pred['target_price']],
        mode='lines+markers',
        line=dict(color=pred['direction_color'], width=3, dash='dash'),
        marker=dict(size=[6, 9], color=pred['direction_color']),
        name=f"AI予測 ({p_delta:+.1f} Pips)"
    ),
    row=1, col=1
)

# Upper bound cone
fig.add_trace(
    go.Scatter(
        x=future_times,
        y=[summary['current_price'], pred['target_price_upper']],
        mode='lines',
        line=dict(color='rgba(99, 102, 241, 0.6)', width=1, dash='dot'),
        name="想定レンジ上限"
    ),
    row=1, col=1
)

# Lower bound cone with fill
fig.add_trace(
    go.Scatter(
        x=future_times,
        y=[summary['current_price'], pred['target_price_lower']],
        mode='lines',
        line=dict(color='rgba(99, 102, 241, 0.6)', width=1, dash='dot'),
        fill='tonexty',
        fillcolor='rgba(99, 102, 241, 0.15)',
        name=f"{target_hours}h後 予測コーン"
    ),
    row=1, col=1
)

# Subplot Indicator based on user selection
if sub_indicator == "RSI (14)":
    if 'RSI14' in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df['RSI14'], line=dict(color='#c084fc', width=1.5), name='RSI(14)'),
            row=2, col=1
        )
        fig.add_hline(y=70, line=dict(color='rgba(239, 68, 68, 0.6)', dash='dash', width=1), row=2, col=1)
        fig.add_hline(y=30, line=dict(color='rgba(16, 185, 129, 0.6)', dash='dash', width=1), row=2, col=1)
elif sub_indicator == "Slow Stochastics":
    if 'Stoch_K' in plot_df.columns and 'Stoch_D' in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df['Stoch_K'], line=dict(color='#38bdf8', width=1.5), name='%K (Slow)'),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df['Stoch_D'], line=dict(color='#f59e0b', width=1.5), name='%D (Slow)'),
            row=2, col=1
        )
        fig.add_hline(y=80, line=dict(color='rgba(239, 68, 68, 0.6)', dash='dash', width=1), row=2, col=1)
        fig.add_hline(y=20, line=dict(color='rgba(16, 185, 129, 0.6)', dash='dash', width=1), row=2, col=1)
else:  # MACD
    if 'MACD' in plot_df.columns and 'MACD_Signal' in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df['MACD'], line=dict(color='#38bdf8', width=1.5), name='MACD'),
            row=2, col=1
        )
        fig.add_trace(
            go.Scatter(x=plot_df.index, y=plot_df['MACD_Signal'], line=dict(color='#f59e0b', width=1.5), name='Signal'),
            row=2, col=1
        )
        colors = ['#26a69a' if val >= 0 else '#ef5350' for val in plot_df['MACD_Hist']]
        fig.add_trace(
            go.Bar(x=plot_df.index, y=plot_df['MACD_Hist'], marker_color=colors, name='Hist'),
            row=2, col=1
        )

fig.update_layout(
    template='plotly_dark',
    plot_bgcolor='#0f172a',
    paper_bgcolor='#0b0f19',
    height=580,
    margin=dict(l=40, r=40, t=30, b=30),
    xaxis_rangeslider_visible=False,
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

# Apply rangebreaks to completely eliminate weekend gaps and seamlessly connect from last week
fig.update_xaxes(
    rangebreaks=rangebreaks_cfg,
    range=[plot_df.index[-50], cone_end_time + pd.Timedelta(hours=1.5)],
    row=1, col=1
)
fig.update_xaxes(
    rangebreaks=rangebreaks_cfg,
    range=[plot_df.index[-50], cone_end_time + pd.Timedelta(hours=1.5)],
    row=2, col=1
)

st.plotly_chart(fig, use_container_width=True)


# 7. Deep Multi-Factor Tabs (Brain, US Treasury/Rates, Technicals, FedWatch, News)
tab_brain, tab_treasury, tab_tech, tab_fed, tab_news = st.tabs([
    "🧠 かしこい頭脳 AI推論レポート",
    "🇺🇸 米国長短金利・米国債推移",
    "📐 高度テクニカル分析 & レジーム",
    "🏛️ CME FedWatch 金利観測",
    "📰 最新為替ニュース & センチメント"
])

tech_diag = pred.get('tech_diag', {})
ai_reasoning = pred.get('ai_reasoning', {})

with tab_brain:
    col_b1, col_b2 = st.columns([1.75, 1.25])
    
    with col_b1:
        st.markdown("#### 📝 AIマクロストラテジスト 総合推論レポート")
        ai_insight = generate_llm_insight(pred, summary, fedwatch, news_items, treasury=treasury, api_key=gemini_key)
        st.markdown(ai_insight)
    
    with col_b2:
        st.markdown("#### ⚖️ 5因子モデルのUSD寄与度スコア")
        scores = pred['scores']
        
        score_df = pd.DataFrame([
            {"ファクター": "高度テクニカル総合 (一目/ADX/MA/オシレーター)", "寄与度": scores['technical'], "配分レンジ": "±35 pt"},
            {"ファクター": "米国長短金利・米国債推移 (3M〜30Y/TLT/相関)", "寄与度": scores.get('treasury', 0.0), "配分レンジ": "±25 pt"},
            {"ファクター": "FedWatch金融政策 (次回FOMC)", "寄与度": scores['fedwatch'], "配分レンジ": "±20 pt"},
            {"ファクター": "ニュースセンチメント (為替速報)", "寄与度": scores['news'], "配分レンジ": "±10 pt"},
            {"ファクター": "直近モメンタム (過去6時間推移)", "寄与度": scores['momentum'], "配分レンジ": "±10 pt"},
            {"ファクター": "総合USDバイアス", "寄与度": scores['composite_usd'], "配分レンジ": "±100 pt"}
        ])
        
        st.dataframe(score_df, use_container_width=True, hide_index=True)

        st.markdown(f"""
        <div class="tech-box" style="margin-top: 12px;">
            <div class="metric-title">🧠 クロスアセット整合性判定</div>
            <div style="font-size: 1.05rem; font-weight: 700; color: #38bdf8; margin-bottom: 4px;">
                {ai_reasoning.get('coherence_label', '分析中')}
            </div>
            <div style="font-size: 0.85rem; color: #cbd5e1;">
                {ai_reasoning.get('coherence_comment', '')}
            </div>
        </div>
        """, unsafe_allow_html=True)

        if ai_reasoning.get('scenarios'):
            st.markdown("##### 🔀 条件付きシナリオ確率推論")
            sc_df = pd.DataFrame([
                {
                    "シナリオ": sc['name'],
                    "確率目安": f"{sc['probability']}%",
                    "予想Pips": sc['expected_pips'],
                    "ターゲット": sc['target_price'],
                }
                for sc in ai_reasoning['scenarios']
            ])
            st.dataframe(sc_df, use_container_width=True, hide_index=True)

        st.markdown("##### 🔍 推論の判断根拠サマリー")
        for reason in pred['reasons']:
            st.markdown(f"- {reason}")

with tab_treasury:
    st.markdown("#### 🇺🇸 米国長短金利・米国債の過去推移 & 為替連動分析")
    st.caption(f"基準データ最終日: {treasury.get('last_date', 'N/A')} | 米国債要因 USDバイアススコア: {treasury.get('us_bias_score', 0.0):+.3f} (寄与度 {pred['scores'].get('treasury', 0.0):+.1f} / ±25 pt)")

    t_yields = treasury.get('yields', {})
    t_chg = treasury.get('changes_bp', {})
    t_curve = treasury.get('curve', {})
    t_bonds = treasury.get('bonds', {})
    t_link = treasury.get('fx_linkage', {})
    t_pos = treasury.get('positioning', {})

    # Top KPI Row
    col_tr1, col_tr2, col_tr3, col_tr4 = st.columns(4)
    with col_tr1:
        st.metric(
            label="米10年債利回り (長期金利)",
            value=f"{t_yields.get('10Y', 0):.3f}%",
            delta=f"前日比 {t_chg.get('10Y_1d', 0):+.1f}bp / 1ヶ月比 {t_chg.get('10Y_1m', 0):+.1f}bp"
        )
    with col_tr2:
        st.metric(
            label="米3ヶ月物利回り (短期金利)",
            value=f"{t_yields.get('3M', 0):.3f}%",
            delta=f"前日比 {t_chg.get('3M_1d', 0):+.1f}bp / 1ヶ月比 {t_chg.get('3M_1m', 0):+.1f}bp"
        )
    with col_tr3:
        st.metric(
            label=f"長短金利差 (10Y-3M)",
            value=f"{t_curve.get('spread_10y_3m', 0):+.3f}%",
            delta=f"{t_curve.get('shape', '')} (1M変化: {t_curve.get('spread_10y_3m_1m_chg_bp', 0):+.1f}bp)",
            delta_color="off"
        )
    with col_tr4:
        st.metric(
            label="20年超米国債ETF (TLT)",
            value=f"${t_bonds.get('TLT_price', 0):.2f}",
            delta=f"週間 {t_bonds.get('TLT_1w_pct', 0):+.2f}% / 1ヶ月 {t_bonds.get('TLT_1m_pct', 0):+.2f}%",
            delta_color="inverse"
        )

    # Narrative & Yield Curve Regime Box
    col_n1, col_n2 = st.columns([1.4, 1])
    with col_n1:
        st.markdown(f"""
        <div class="tech-box">
            <div class="metric-title">📈 イールドカーブ構造 & 米国債フロー診断</div>
            <div style="font-size: 1.15rem; font-weight: 700; color: #38bdf8; margin-bottom: 6px;">
                {t_curve.get('regime_label', '判定中')}
            </div>
            <div style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 8px;">
                {t_curve.get('regime_desc', '')}
            </div>
            <div style="font-size: 0.85rem; color: #94a3b8;">
                ・<b>過去6ヶ月レンジ位置 (10Y)</b>: {t_pos.get('10Y_min_6m', 0):.2f}% 〜 {t_pos.get('10Y_max_6m', 0):.2f}% の上位 <b>{t_pos.get('10Y_pct_rank', 50):.0f}%</b><br>
                ・<b>米国債需給</b>: {t_bonds.get('flow_label', '')} (10年先物ZN=F: {t_bonds.get('ZN_1d_pct', 0):+.2f}% / 2年先物ZT=F: {t_bonds.get('ZT_1d_pct', 0):+.2f}%)
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_n2:
        corr_20 = t_link.get('corr_20d', 0.0)
        corr_60 = t_link.get('corr_60d', 0.0)
        corr_color = "#10b981" if corr_20 >= 0.4 else ("#f59e0b" if corr_20 >= 0.1 else "#ef4444")
        st.markdown(f"""
        <div class="tech-box">
            <div class="metric-title">🔗 米金利 × USD/JPY 相関 & 乖離推論</div>
            <div style="display: flex; gap: 20px; margin-bottom: 8px;">
                <div>20日相関係数: <b style="color: {corr_color}; font-size: 1.15rem;">{corr_20:+.2f}</b></div>
                <div>60日相関係数: <b>{corr_60:+.2f}</b></div>
                <div>DXY: <b>{t_link.get('dxy_price', 0):.2f}</b> ({t_link.get('dxy_1w_pct', 0):+.2f}%)</div>
            </div>
            <div style="font-size: 0.88rem; color: #e2e8f0; margin-bottom: 6px;">
                {t_link.get('divergence_label', '')}
            </div>
            <div style="font-size: 0.82rem; color: #94a3b8;">
                ※相関が高い局面で為替が金利に遅行した場合、AI推論ではキャッチアップ方向への補正を加味します。
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Historical Rate Changes Table (3M, 5Y, 10Y, 30Y)
    rate_summary_df = pd.DataFrame([
        {
            "年限 / 指標": "3ヶ月物 T-Bill (短期金利)",
            "現在利回り": f"{t_yields.get('3M', 0):.3f}%",
            "1週間変化": f"{t_chg.get('3M_1w', 0):+.1f} bp",
            "1ヶ月変化": f"{t_chg.get('3M_1m', 0):+.1f} bp",
            "3ヶ月変化": f"{t_chg.get('3M_3m', 0):+.1f} bp",
            "6ヶ月変化": f"{t_chg.get('3M_6m', 0):+.1f} bp",
        },
        {
            "年限 / 指標": "5年物米国債 (中期金利)",
            "現在利回り": f"{t_yields.get('5Y', 0):.3f}%",
            "1週間変化": f"{t_chg.get('5Y_1w', 0):+.1f} bp",
            "1ヶ月変化": f"{t_chg.get('5Y_1m', 0):+.1f} bp",
            "3ヶ月変化": "-",
            "6ヶ月変化": "-",
        },
        {
            "年限 / 指標": "10年物米国債 (長期金利ベンチマーク)",
            "現在利回り": f"{t_yields.get('10Y', 0):.3f}%",
            "1週間変化": f"{t_chg.get('10Y_1w', 0):+.1f} bp",
            "1ヶ月変化": f"{t_chg.get('10Y_1m', 0):+.1f} bp",
            "3ヶ月変化": f"{t_chg.get('10Y_3m', 0):+.1f} bp",
            "6ヶ月変化": f"{t_chg.get('10Y_6m', 0):+.1f} bp",
        },
        {
            "年限 / 指標": "30年物米国債 (超長期金利)",
            "現在利回り": f"{t_yields.get('30Y', 0):.3f}%",
            "1週間変化": f"{t_chg.get('30Y_1w', 0):+.1f} bp",
            "1ヶ月変化": f"{t_chg.get('30Y_1m', 0):+.1f} bp",
            "3ヶ月変化": "-",
            "6ヶ月変化": "-",
        },
    ])
    st.dataframe(rate_summary_df, use_container_width=True, hide_index=True)

    rates_df = treasury.get('rates_df', pd.DataFrame())
    bonds_df = treasury.get('bonds_df', pd.DataFrame())
    macro_df = treasury.get('macro_df', pd.DataFrame())

    if not rates_df.empty:
        lookback_opt = st.radio(
            "📅 金利・米国債推移 表示期間",
            options=["1ヶ月 (約22営業日)", "3ヶ月 (約63営業日)", "6ヶ月 (全期間)"],
            horizontal=True,
            index=2
        )
        n_days = 22 if "1ヶ月" in lookback_opt else (63 if "3ヶ月" in lookback_opt else len(rates_df))
        r_plot = rates_df.iloc[-n_days:]

        # Chart 1: Historical US Short/Long Yields & 10Y-3M Spread
        fig_rates = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.68, 0.32],
            subplot_titles=("米国長短金利の推移 (3ヶ月・5年・10年・30年利回り %)", "長短金利差スプレッド (10Y - 3M %)")
        )
        rate_colors = {'3M': '#38bdf8', '5Y': '#a855f7', '10Y': '#f59e0b', '30Y': '#ec4899'}
        rate_names = {'3M': '3ヶ月短期 (^IRX)', '5Y': '5年 (^FVX)', '10Y': '10年長期 (^TNX)', '30Y': '30年 (^TYX)'}
        for col_name in ['3M', '5Y', '10Y', '30Y']:
            if col_name in r_plot.columns:
                fig_rates.add_trace(
                    go.Scatter(
                        x=r_plot.index,
                        y=r_plot[col_name],
                        name=rate_names[col_name],
                        line=dict(color=rate_colors[col_name], width=2.3 if col_name in ['3M', '10Y'] else 1.5)
                    ),
                    row=1, col=1
                )

        if 'Spread_10Y_3M' in r_plot.columns:
            fig_rates.add_trace(
                go.Scatter(
                    x=r_plot.index,
                    y=r_plot['Spread_10Y_3M'],
                    name='10Y - 3M スプレッド',
                    line=dict(color='#10b981', width=1.8),
                    fill='tozeroy',
                    fillcolor='rgba(16, 185, 129, 0.15)'
                ),
                row=2, col=1
            )
            fig_rates.add_hline(y=0.0, line=dict(color='#ef4444', dash='dash', width=1), row=2, col=1)

        fig_rates.update_layout(
            template='plotly_dark',
            plot_bgcolor='#0f172a',
            paper_bgcolor='#0b0f19',
            height=480,
            margin=dict(l=40, r=30, t=35, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_rates, use_container_width=True)

        # Chart 2 (2 Columns): Yield Curve Snapshot Comparison + Bond ETFs vs USD/JPY
        col_c1, col_c2 = st.columns(2)
        with col_c1:
            snapshots = t_curve.get('snapshots', {})
            if snapshots:
                fig_curve = go.Figure()
                tenors = ['3M', '5Y', '10Y', '30Y']
                snap_styles = {
                    '現在': dict(color='#38bdf8', width=3, dash='solid'),
                    '1週間前': dict(color='#10b981', width=2, dash='dash'),
                    '1ヶ月前': dict(color='#f59e0b', width=1.8, dash='dot'),
                    '3ヶ月前': dict(color='#94a3b8', width=1.5, dash='dashdot'),
                }
                for snap_label, vals in snapshots.items():
                    y_vals = [vals.get(t) for t in tenors]
                    if all(v is not None for v in y_vals):
                        fig_curve.add_trace(go.Scatter(
                            x=tenors, y=y_vals, mode='lines+markers',
                            name=snap_label, line=snap_styles.get(snap_label, {})
                        ))
                fig_curve.update_layout(
                    title="イールドカーブ形状の過去比較 (現在 vs 過去)",
                    template='plotly_dark',
                    plot_bgcolor='#0f172a',
                    paper_bgcolor='#0b0f19',
                    height=360,
                    yaxis_title="利回り (%)",
                    margin=dict(l=40, r=20, t=45, b=30),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_curve, use_container_width=True)

        with col_c2:
            if not bonds_df.empty and not macro_df.empty and 'USDJPY' in macro_df.columns:
                fig_bond_fx = go.Figure()
                b_slice = bonds_df.iloc[-n_days:]
                m_slice = macro_df.iloc[-n_days:]
                for b_col, b_name, b_color in [
                    ('TLT', '長期国債ETF (TLT)', '#ec4899'),
                    ('IEF', '中期国債ETF (IEF)', '#a855f7'),
                    ('SHY', '短期国債ETF (SHY)', '#38bdf8')
                ]:
                    if b_col in b_slice.columns:
                        s_b = b_slice[b_col].dropna()
                        if not s_b.empty and s_b.iloc[0] != 0:
                            fig_bond_fx.add_trace(go.Scatter(
                                x=s_b.index, y=(s_b / s_b.iloc[0]) * 100.0,
                                name=b_name, line=dict(color=b_color, width=1.8)
                            ))
                s_fx = m_slice['USDJPY'].dropna()
                if not s_fx.empty and s_fx.iloc[0] != 0:
                    fig_bond_fx.add_trace(go.Scatter(
                        x=s_fx.index, y=(s_fx / s_fx.iloc[0]) * 100.0,
                        name='USD/JPY (基準=100)', line=dict(color='#facc15', width=2.4)
                    ))
                fig_bond_fx.update_layout(
                    title="米国債価格(ETF) vs USD/JPY 相対推移 (期初=100)",
                    template='plotly_dark',
                    plot_bgcolor='#0f172a',
                    paper_bgcolor='#0b0f19',
                    height=360,
                    yaxis_title="相対指数 (期初=100)",
                    margin=dict(l=40, r=20, t=45, b=30),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig_bond_fx, use_container_width=True)
    else:
        st.info("米国債・金利チャートデータ取得中です。")

with tab_tech:
    st.markdown("#### 📐 高度テクニカル精密分析 (トレンド・一目・オシレーター)")
    
    # Row 1: Market Regime & Ichimoku Diagnostics
    col_t1, col_t2 = st.columns(2)
    
    with col_t1:
        st.markdown(f"""
        <div class="tech-box">
            <div class="metric-title">🏛️ 相場環境レジーム & ADXトレンド強度</div>
            <div style="font-size: 1.3rem; font-weight: 700; color: {tech_diag.get('regime_color', '#38bdf8')}; margin-bottom: 6px;">
                {tech_diag.get('regime_label', '判定中')}
            </div>
            <div style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 8px;">
                {tech_diag.get('regime_desc', '')}
            </div>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 0.85rem;">
                <div>ADX(14): <b>{tech_diag.get('adx', 0):.1f}</b></div>
                <div>+DI: <b style="color: #10b981;">{tech_diag.get('plus_di', 0):.1f}</b></div>
                <div>-DI: <b style="color: #ef4444;">{tech_diag.get('minus_di', 0):.1f}</b></div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
    with col_t2:
        st.markdown(f"""
        <div class="tech-box">
            <div class="metric-title">☁️ 一目均衡表 (Ichimoku Kinko Hyo) 診断</div>
            <div style="font-size: 1.3rem; font-weight: 700; color: {tech_diag.get('ichimoku_color', '#f59e0b')}; margin-bottom: 6px;">
                {tech_diag.get('ichimoku_pos_label', '判定中')}
            </div>
            <div style="font-size: 0.85rem; color: #cbd5e1; margin-bottom: 8px;">
                シグナル: <b>{tech_diag.get('tk_cross_label', '')}</b>
            </div>
            <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; font-size: 0.85rem;">
                <div>転換線: <b>{tech_diag.get('tenkan', 0):.{summary['decimal_places']}f}</b></div>
                <div>基準線: <b>{tech_diag.get('kijun', 0):.{summary['decimal_places']}f}</b></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Row 2: Oscillators, Price Action & S/R Levels
    col_t3, col_t4 = st.columns(2)
    latest_row = df.iloc[-1]
    
    with col_t3:
        st.markdown("##### ⚡ オシレーター & ボリンジャーバンド状態")
        st.write(f"- **RSI (14期間)**: **{latest_row.get('RSI14', 50):.1f}** ({'買われすぎ警戒' if latest_row.get('RSI14', 50) > 70 else ('売られすぎ反発期待' if latest_row.get('RSI14', 50) < 30 else '中立ゾーン')})")
        st.write(f"- **Slow Stochastics (14, 3, 3)**: **{tech_diag.get('stoch_status', '')}**")
        st.write(f"- **MACD**: **{latest_row.get('MACD', 0):.4f}** (Signal: {latest_row.get('MACD_Signal', 0):.4f} / Hist: {latest_row.get('MACD_Hist', 0):.4f})")
        st.write(f"- **ボリンジャーバンド**: **{tech_diag.get('bb_state_label', 'バンド内推移')}** (上限 {latest_row.get('BB_Upper2', 0):.{summary['decimal_places']}f} / 下限 {latest_row.get('BB_Lower2', 0):.{summary['decimal_places']}f})")
        
    with col_t4:
        st.markdown("##### 🛡️ プライスアクション & 水準（支持線・抵抗線）")
        pa = tech_diag.get('price_action', {})
        st.write(f"- **直近ローソク足プライスアクション**: **{pa.get('pattern', '通常')}** ({'強気' if pa.get('signal')=='BULLISH' else ('弱気' if pa.get('signal')=='BEARISH' else '中立')})")
        st.write(f"- **上値レジスタンス 1**: **{sr_levels['resistances'][0]:.{summary['decimal_places']}f}**" if sr_levels['resistances'] else "- レジスタンス: なし")
        if len(sr_levels['resistances']) > 1:
            st.write(f"- **上値レジスタンス 2**: **{sr_levels['resistances'][1]:.{summary['decimal_places']}f}**")
        st.write(f"- **下値サポート 1**: **{sr_levels['supports'][0]:.{summary['decimal_places']}f}**" if sr_levels['supports'] else "- サポート: なし")
        if len(sr_levels['supports']) > 1:
            st.write(f"- **下値サポート 2**: **{sr_levels['supports'][1]:.{summary['decimal_places']}f}**")
        st.write(f"- **1時間足 ATR**: **{latest_row.get('ATR14', 0):.{summary['decimal_places']}f}** (約 {latest_row.get('ATR14', 0)/summary['pip_value']:.1f} Pips)")

with tab_fed:
    st.markdown("#### 🏛️ CME FedWatch（次回FOMC 金利予想確率）")
    
    col_f1, col_f2, col_f3 = st.columns(3)
    with col_f1:
        st.metric("次回FOMC日程", fedwatch.get('next_meeting_date', '未定'), f"あと約 {fedwatch.get('days_to_meeting', '-')} 日")
    with col_f2:
        st.metric("現在のFF金利水準", fedwatch.get('current_target', '3.75%-4.00%'), f"EFFR: {fedwatch.get('current_effr')}%")
    with col_f3:
        st.metric("政策スタンス判定", fedwatch.get('stance', '中立'), f"ドルバイアス: {fedwatch.get('us_bias_score', 0):+.2f}")
    
    st.markdown("##### 📊 次回会合における政策金利シナリオ確率")
    p_hold = fedwatch.get('hold_prob', 0.0)
    p_cut = fedwatch.get('cut_prob', 0.0)
    p_hike = fedwatch.get('hike_prob', 0.0)
    
    st.write(f"**据え置き ({p_hold}%)**")
    st.progress(min(1.0, p_hold / 100.0))
    
    st.write(f"**利下げ ({p_cut}%)**")
    st.progress(min(1.0, p_cut / 100.0))
    
    st.write(f"**利上げ ({p_hike}%)**")
    st.progress(min(1.0, p_hike / 100.0))
    
    st.info(f"💡 **為替への影響解説**: {fedwatch.get('summary_text')}")
    
    if fedwatch.get('all_meetings'):
        st.markdown("##### 📅 今後のFOMC会合予定と金利織り込み")
        m_list = []
        for m in fedwatch['all_meetings']:
            probs_str = ", ".join([f"{k}: {v}%" for k, v in m.get('probabilities', {}).items()])
            m_list.append({"会合日": m['date'], "先物限月": m['contract'], "金利織り込み": probs_str})
        st.dataframe(pd.DataFrame(m_list), use_container_width=True, hide_index=True)

with tab_news:
    st.markdown("#### 📰 最新の為替・ドル円・FRB関連ニュース速報")
    st.caption(f"収集件数: {news_summary['total_news']}件 | 強気: {news_summary['bullish_count']}件 / 弱気: {news_summary['bearish_count']}件 / 中立: {news_summary['neutral_count']}件")
    
    st.info(f"**現在のニュース全体センチメント**: {news_summary['overall_sentiment']}")
    
    for item in news_items:
        sent_color = "#10b981" if "BULLISH" in item['sentiment'] else ("#ef4444" if "BEARISH" in item['sentiment'] else "#94a3b8")
        st.markdown(f"""
        <div class="news-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: #94a3b8; font-size: 0.8rem;">{item['source']} • {item['published']}</span>
                <span style="color: {sent_color}; font-size: 0.8rem; font-weight: 700;">{item['sentiment']}</span>
            </div>
            <a href="{item['link']}" target="_blank" class="news-title">{item['title']}</a>
        </div>
        """, unsafe_allow_html=True)

# 8. Bottom Section: Gaitame.com / Chicago IMM Speculator JPY Position & FX Intervention Risk AI Analysis
st.markdown("---")
st.markdown("## 🚨 為替介入リスク AI詳細分析（外為どっとコム / シカゴIMM通貨先物 × 過去介入データ比較）")

try:
    imm_bundle = load_imm_intervention_data()

    # Always express spot rate in JPY per 1 USD regardless of selected display pair
    current_usd_jpy = (
        float(summary["current_price"])
        if pair_selection == "USD/JPY"
        else (1.0 / float(summary["current_price"]) if summary["current_price"] else 0.0)
    )

    intervention_eval = evaluate_intervention_probability(
        usd_jpy_rate=current_usd_jpy,
        bundle=imm_bundle,
        news_items=news_items,
        treasury=treasury,
        now_dt=now_jst,
    )

    imm_latest = imm_bundle["latest"]
    imm_stats = imm_bundle["stats"]
    imm_df = imm_bundle["imm_df"]
    usdjpy_hist = imm_bundle["usdjpy_daily"]
    is_over_160 = intervention_eval["is_over_160"]
    active_eval = intervention_eval["active"]
    sim_160_eval = intervention_eval.get("sim_160")

    # Source metadata & status caption
    status_badge_color = "#10b981" if imm_bundle["source_status"] == "live" else "#f59e0b"
    status_badge_text = "LIVE取得" if imm_bundle["source_status"] == "live" else "フォールバック参照"
    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:14px;">
            <div style="font-size:0.86rem; color:#94a3b8;">
                <span style="background:rgba(16,185,129,0.16); color:{status_badge_color}; border:1px solid {status_badge_color}; padding:2px 8px; border-radius:6px; font-weight:700; margin-right:6px;">
                    {status_badge_text}
                </span>
                データソース: <b>{imm_bundle['source_label']}</b> ｜ 最新集計日: <b>{imm_latest['date']}</b> ｜
                <a href="{imm_bundle['gaitame_url']}" target="_blank" style="color:#38bdf8;">外為どっとコム IMM公式ページ ↗</a>
                ／
                <a href="{imm_bundle['gaitame_media_url']}" target="_blank" style="color:#38bdf8;">今週のIMMポジション解説 ↗</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # AI report cache (avoid re-calling Gemini on unrelated chart widget changes)
    col_btn1, col_btn2 = st.columns([3.5, 1])
    with col_btn2:
        rerun_ai_btn = st.button("🤖 AI詳細再検討を実行", use_container_width=True, key="btn_rerun_intervention_ai")

    ai_cache_key = (imm_latest["date"], round(current_usd_jpy, 1), bool(gemini_key), imm_bundle["source_status"])
    cached_ai = st.session_state.get("intervention_ai_cache")
    if rerun_ai_btn or cached_ai is None or cached_ai.get("key") != ai_cache_key:
        with st.spinner("シカゴIMM投機筋ポジションと過去の為替介入実績をAIで詳細比較・確率検討中..."):
            ai_report = generate_intervention_ai_report(
                bundle=imm_bundle,
                evaluation=intervention_eval,
                treasury=treasury,
                api_key=gemini_key,
            )
        st.session_state["intervention_ai_cache"] = {"key": ai_cache_key, "data": ai_report}
    else:
        ai_report = cached_ai["data"]

    display_prob = float(ai_report["ai_probability_pct"])
    if display_prob >= 70:
        display_risk_color = "#ef4444"
        display_risk_label = "極めて高い (厳戒警報)"
    elif display_prob >= 52:
        display_risk_color = "#f97316"
        display_risk_label = "高い (警戒水準)"
    elif display_prob >= 35:
        display_risk_color = "#f59e0b"
        display_risk_label = "中程度 (注意監視)"
    elif display_prob >= 20:
        display_risk_color = "#38bdf8"
        display_risk_label = "やや低い (観察継続)"
    else:
        display_risk_color = "#10b981"
        display_risk_label = "低い (待機圏)"

    # Threshold Banner (>= 160 JPY/USD Active Alert vs Simulation Mode)
    with col_btn1:
        if is_over_160:
            st.markdown(
                f"""
                <div style="background:linear-gradient(135deg, rgba(239,68,68,0.22) 0%, rgba(127,29,29,0.28) 100%);
                            border:1px solid {display_risk_color}; border-radius:10px; padding:12px 16px;">
                    <div style="font-size:1.05rem; font-weight:800; color:{display_risk_color};">
                        ⚠️ 160.00円/USD 以上 検知中（現在: {current_usd_jpy:.3f} 円/USD）— 為替介入 警戒対象圏
                    </div>
                    <div style="font-size:0.84rem; color:#e2e8f0; margin-top:2px;">
                        AI詳細検討による現在の為替介入可能性: <b style="color:{display_risk_color}; font-size:0.98rem;">{display_prob:.1f}%（{display_risk_label}）</b>
                        ｜ ベース統計確率: {active_eval['probability_pct']:.1f}% ｜ 判定エンジン: {ai_report['engine_label']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            sim_p = sim_160_eval["probability_pct"] if sim_160_eval else display_prob
            st.markdown(
                f"""
                <div style="background:linear-gradient(135deg, rgba(56,189,248,0.14) 0%, rgba(30,41,59,0.6) 100%);
                            border:1px solid #38bdf8; border-radius:10px; padding:12px 16px;">
                    <div style="font-size:1.02rem; font-weight:700; color:#38bdf8;">
                        ℹ️ 現在レートは160円/USD未満（現在: {current_usd_jpy:.3f} 円/USD）— 160円到達時シミュレーション併記
                    </div>
                    <div style="font-size:0.84rem; color:#e2e8f0; margin-top:2px;">
                        現在の待機確率: <b>{display_prob:.1f}%（{display_risk_label}）</b> ｜
                        <b>仮に160.50円/USDへ到達した場合の介入可能性: <span style="color:#f59e0b;">{sim_p:.1f}%</span></b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Top Row: Gauge Chart | Key IMM & Intervention KPIs | Factor Breakdown Bar Chart
    col_i1, col_i2, col_i3 = st.columns([1.15, 1.3, 1.25])

    with col_i1:
        gauge_title = (
            "為替介入 可能性 (USD/JPY ≥160)"
            if is_over_160
            else "現在レートの介入可能性 (待機)"
        )
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=display_prob,
                number={"suffix": "%", "font": {"size": 44, "color": display_risk_color}},
                title={"text": f"{gauge_title}<br><span style='font-size:13px;color:#cbd5e1;'>{display_risk_label}</span>", "font": {"size": 15, "color": "#e2e8f0"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#94a3b8", "tickwidth": 1},
                    "bar": {"color": display_risk_color, "thickness": 0.28},
                    "bgcolor": "#0f172a",
                    "borderwidth": 1,
                    "bordercolor": "#334155",
                    "steps": [
                        {"range": [0, 20], "color": "rgba(16, 185, 129, 0.20)"},
                        {"range": [20, 35], "color": "rgba(56, 189, 248, 0.20)"},
                        {"range": [35, 52], "color": "rgba(245, 158, 11, 0.22)"},
                        {"range": [52, 70], "color": "rgba(249, 115, 22, 0.26)"},
                        {"range": [70, 100], "color": "rgba(239, 68, 68, 0.30)"},
                    ],
                    "threshold": {
                        "line": {"color": "#f8fafc", "width": 3},
                        "thickness": 0.8,
                        "value": active_eval["probability_pct"],
                    },
                },
            )
        )
        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f19",
            height=290,
            margin=dict(l=22, r=22, t=55, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.caption(f"白線: ベース統計確率 ({active_eval['probability_pct']:.1f}%) ／ 針・数値: AI総合判定 ({display_prob:.1f}%)")

    with col_i2:
        net_val = imm_latest["net"]
        net_color = "#10b981" if net_val > 0 else "#ef4444"
        st.markdown(
            f"""
            <div class="tech-box" style="height:290px; display:flex; flex-direction:column; justify-content:space-between;">
                <div>
                    <div class="metric-title">📊 シカゴIMM 投機筋 円ネットポジション</div>
                    <div style="font-size:1.75rem; font-weight:800; color:{net_color};">
                        {net_val:+,} 枚
                    </div>
                    <div style="font-size:0.84rem; color:#cbd5e1; margin-bottom:8px;">
                        {imm_latest['side_label']} （集計日: {imm_latest['date']}）
                    </div>
                </div>
                <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:0.84rem; color:#e2e8f0;">
                    <div>円買い(Long):<br><b>{imm_latest['long']:,} 枚</b></div>
                    <div>円売り(Short):<br><b>{imm_latest['short']:,} 枚</b></div>
                    <div>前週比変化:<br><b>{imm_latest['wow_change']:+,} 枚</b></div>
                    <div>4週間変化:<br><b>{imm_latest['change_4w']:+,} 枚</b></div>
                    <div>過去160円超介入平均:<br><b>{imm_stats['avg_imm_over_160']:+,} 枚</b></div>
                    <div>過去平均との差:<br><b>{active_eval['gap_vs_160_avg']:+,} 枚</b></div>
                </div>
                <div style="font-size:0.78rem; color:#94a3b8; border-top:1px solid #334155; padding-top:6px;">
                    パーセンタイル: <b>{imm_latest['percentile_rank']:.1f}%</b> ｜ 3年Zスコア: <b>{imm_latest['z_score']:+.2f}</b> ｜ OI比: <b>{imm_latest['net_pct_oi']:+.1f}%</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_i3:
        factor_target = active_eval if is_over_160 else (sim_160_eval or active_eval)
        factor_title = "確率寄与ファクター内訳 (現在)" if is_over_160 else "寄与内訳 (160.50円到達試算)"
        f_names = [f["name"] for f in factor_target["factors"]][::-1]
        f_scores = [f["score"] for f in factor_target["factors"]][::-1]
        f_max = [f["max"] for f in factor_target["factors"]][::-1]
        f_labels = [f"{s:.1f} / {m} pt" for s, m in zip(f_scores, f_max)]
        f_colors = [
            "#ef4444" if (s / m) >= 0.7 else ("#f59e0b" if (s / m) >= 0.45 else "#38bdf8")
            for s, m in zip(f_scores, f_max)
        ]
        fig_factors = go.Figure(
            go.Bar(
                x=f_scores,
                y=f_names,
                orientation="h",
                marker_color=f_colors,
                text=f_labels,
                textposition="auto",
            )
        )
        fig_factors.update_layout(
            title=dict(text=factor_title, font=dict(size=14, color="#e2e8f0")),
            template="plotly_dark",
            plot_bgcolor="#0f172a",
            paper_bgcolor="#0b0f19",
            height=290,
            margin=dict(l=10, r=20, t=42, b=28),
            xaxis=dict(title="寄与ポイント (pt)", range=[0, 38]),
        )
        st.plotly_chart(fig_factors, use_container_width=True)

    # Full-width Historical Comparison Chart (IMM Net Positions + Past Interventions + USD/JPY 160 line)
    if not imm_df.empty:
        fig_imm = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.08,
            row_heights=[0.56, 0.44],
            subplot_titles=(
                "シカゴIMM投機筋 円ネットポジション推移（緑＝円買い越し / 赤＝円売り越し）× 過去為替介入",
                "USD/JPY 日足推移 × 160円/USD警戒ライン × 過去為替介入実績",
            ),
        )

        bar_colors = ["#10b981" if v >= 0 else "#ef4444" for v in imm_df["net"]]
        fig_imm.add_trace(
            go.Bar(
                x=imm_df["date"],
                y=imm_df["net"],
                marker_color=bar_colors,
                name="IMM円ネットポジション (枚)",
                opacity=0.85,
            ),
            row=1,
            col=1,
        )
        fig_imm.add_hline(
            y=imm_stats["avg_imm_over_160"],
            line=dict(color="#f59e0b", dash="dash", width=1.4),
            annotation_text=f"160円以上介入時平均 ({imm_stats['avg_imm_over_160']:+,}枚)",
            annotation_position="bottom left",
            row=1,
            col=1,
        )

        if usdjpy_hist is not None and not usdjpy_hist.empty:
            fig_imm.add_trace(
                go.Scatter(
                    x=usdjpy_hist.index,
                    y=usdjpy_hist["close"],
                    mode="lines",
                    line=dict(color="#38bdf8", width=1.8),
                    name="USD/JPY (日足)",
                ),
                row=2,
                col=1,
            )

        fig_imm.add_hline(
            y=160.0,
            line=dict(color="#ef4444", dash="dash", width=1.6),
            annotation_text="160.00 円/USD 警戒ライン",
            annotation_position="top left",
            row=2,
            col=1,
        )

        # Mark each historical FX intervention event on both panels using add_shape (safe across Plotly 5/6)
        ev_dates = [ev["date"] for ev in imm_bundle["interventions"]]
        ev_levels = [ev["usdjpy_level"] for ev in imm_bundle["interventions"]]
        ev_texts = [f"{ev['period_label']}<br>{ev['amount_trillion_jpy']:.2f}兆円" for ev in imm_bundle["interventions"]]
        for ev in imm_bundle["interventions"]:
            ev_color = "#f43f5e" if ev["usdjpy_level"] >= 160.0 else "#facc15"
            fig_imm.add_shape(
                type="line",
                x0=ev["date"],
                x1=ev["date"],
                y0=0,
                y1=1,
                xref="x",
                yref="y domain",
                line=dict(color=ev_color, width=1.1, dash="dot"),
                opacity=0.65,
            )
            fig_imm.add_shape(
                type="line",
                x0=ev["date"],
                x1=ev["date"],
                y0=0,
                y1=1,
                xref="x2",
                yref="y2 domain",
                line=dict(color=ev_color, width=1.1, dash="dot"),
                opacity=0.65,
            )

        fig_imm.add_trace(
            go.Scatter(
                x=ev_dates,
                y=ev_levels,
                mode="markers+text",
                marker=dict(size=10, color="#f43f5e", symbol="diamond", line=dict(color="#f8fafc", width=1)),
                text=[f"{ev['amount_trillion_jpy']:.1f}兆" for ev in imm_bundle["interventions"]],
                textposition="top center",
                textfont=dict(size=10, color="#fda4af"),
                hovertext=ev_texts,
                hoverinfo="text+x",
                name="過去の為替介入実績",
            ),
            row=2,
            col=1,
        )

        fig_imm.update_layout(
            template="plotly_dark",
            plot_bgcolor="#0f172a",
            paper_bgcolor="#0b0f19",
            height=540,
            margin=dict(l=45, r=30, t=38, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            bargap=0.1,
        )
        fig_imm.update_yaxes(title_text="枚数 (Long - Short)", row=1, col=1)
        fig_imm.update_yaxes(title_text="USD/JPY (円)", row=2, col=1)
        st.plotly_chart(fig_imm, use_container_width=True)

    # Historical Intervention Comparison Table (including Current Snapshot row at top)
    st.markdown("#### 📋 現在データ vs 過去の為替介入実績 比較一覧")
    comp_rows = [
        {
            "時期 / 区分": f"★ 現在（最新IMM: {imm_latest['date']}）",
            "介入タイプ": "監視中（160円以上）" if is_over_160 else "待機（160円未満）",
            "規模 (兆円)": "-",
            "USD/JPY水準": f"{current_usd_jpy:.2f} 円",
            "IMM円ネット (枚)": f"{imm_latest['net']:+,}",
            "買い / 売り内訳": f"{imm_latest['long']:,} / {imm_latest['short']:,}",
            "備考・類似性": f"前週比 {imm_latest['wow_change']:+,}枚 / 4週比 {imm_latest['change_4w']:+,}枚 / 160円超介入平均比 {active_eval['gap_vs_160_avg']:+,}枚",
        }
    ]
    for ev in reversed(imm_bundle["interventions"]):
        verified_mark = "" if ev.get("imm_data_verified") else " ※参照値"
        comp_rows.append(
            {
                "時期 / 区分": ev["period_label"],
                "介入タイプ": ev["type"],
                "規模 (兆円)": f"{ev['amount_trillion_jpy']:.2f}",
                "USD/JPY水準": f"{ev['usdjpy_level']:.2f} 円",
                "IMM円ネット (枚)": f"{ev['imm_net_before']:+,}{verified_mark}",
                "買い / 売り内訳": f"{ev['imm_long_before']:,} / {ev['imm_short_before']:,}",
                "備考・類似性": ev["note"],
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    # Detailed AI Report Card
    st.markdown(f"#### 🤖 AI詳細検討レポート（{ai_report['engine_label']}）")
    with st.container(border=True):
        st.markdown(ai_report["report_md"])

    # Recent Gaitame.com IMM Reports if retrieved
    g_articles = imm_bundle.get("gaitame_articles", [])
    if g_articles:
        with st.expander("📰 外為どっとコム「今週のIMMポジション」最新記事リンク", expanded=False):
            for art in g_articles:
                st.markdown(f"- [{art['title']}]({art['link']}) ({art['published']})")

except Exception as imm_err:
    st.warning(f"シカゴIMM・為替介入リスク分析セクションの表示中にエラーが発生しました: {imm_err}")

st.markdown("---")
st.caption("⚠️ 免責事項: 本アプリは統計モデルおよびAIによる推論情報を提供するものであり、将来の利益を保証するものではありません。外国為替証拠金取引(FX)は元本損失リスクが伴うため、投資判断は自己責任で行ってください。")
