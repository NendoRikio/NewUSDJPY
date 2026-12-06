"""
Forex AI Brain Engine.
Combines Advanced Technical Analysis (MA, RSI, MACD, Ichimoku, ADX/DMI, Stochastics, Price Action),
US Short/Long-Term Treasury Yields & Bond Flow Dynamics, CME FedWatch, News Sentiment, and LLM (Gemini)
to estimate price direction, Pips movement, and probabilistic scenarios 5 to 6 hours into the future.
"""
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import math
import os
import pandas as pd
import numpy as np

from technical import get_advanced_technical_summary, find_support_resistance


def analyze_market_hours(now_dt: datetime = None) -> tuple[str, float]:
    """
    Evaluates current global FX session and volatility multiplier based on JST.
    Tokyo: 09:00 - 15:00 JST (vol factor: 0.90)
    London: 16:00 - 01:00 JST (vol factor: 1.35)
    New York: 21:00 - 06:00 JST (vol factor: 1.15 - 1.55)
    """
    if now_dt is None:
        now_dt = datetime.now(ZoneInfo('Asia/Tokyo'))
    now_hour = now_dt.hour
    if 21 <= now_hour or now_hour < 1:
        return "ロンドン & NY 重複市場 (最大流動性・急変動警戒)", 1.55
    elif 1 <= now_hour < 6:
        return "ニューヨーク市場 後半 (トレンド継続・手仕舞い)", 1.15
    elif 6 <= now_hour < 9:
        return "オセアニア市場 (薄商い・突発的変動注意)", 0.75
    elif 9 <= now_hour < 15:
        return "東京市場 (実需・仲値・比較的安定推移)", 0.90
    elif 15 <= now_hour < 17:
        return "欧州参入序盤 (欧州勢の初動)", 1.10
    else:
        return "ロンドン市場 (欧州本格参入・活発)", 1.35


def _build_cross_asset_reasoning(
    tech_score: float,
    treasury_score: float,
    fed_score: float,
    news_score: float,
    momentum_score: float,
    tech_diag: dict,
    treasury: dict,
    sr_levels: dict,
    summary: dict,
    pred_info: dict,
    is_usdjpy: bool
) -> dict:
    """
    Synthesizes intelligent cross-asset reasoning across Technicals, US Treasury Yields,
    FedWatch, and Price Action, and generates conditional Bull/Base/Bear scenarios.
    """
    dec = summary['decimal_places']
    pip_val = summary['pip_value']
    curr_price = summary['current_price']
    pair = pred_info['pair']

    yields = treasury.get('yields', {})
    chg = treasury.get('changes_bp', {})
    curve = treasury.get('curve', {})
    bonds = treasury.get('bonds', {})
    fx_link = treasury.get('fx_linkage', {})
    pos = treasury.get('positioning', {})

    y10 = yields.get('10Y', 0.0)
    y3m = yields.get('3M', 0.0)
    y10_1w = chg.get('10Y_1w', 0.0)
    y10_1m = chg.get('10Y_1m', 0.0)
    y10_6m = chg.get('10Y_6m', 0.0)
    y3m_1m = chg.get('3M_1m', 0.0)
    pct_rank = pos.get('10Y_pct_rank', 50.0)
    corr_20d = fx_link.get('corr_20d', 0.0)
    div_sig = fx_link.get('divergence_signal', 'NEUTRAL')
    div_label = fx_link.get('divergence_label', '')

    # 1. Cross-Asset Coherence Diagnosis (in USD terms first, then translated to pair)
    usd_tech_bull = tech_score > 4.0
    usd_tech_bear = tech_score < -4.0
    usd_rate_bull = treasury_score > 2.5
    usd_rate_bear = treasury_score < -2.5
    usd_fed_bull = fed_score > 2.0
    usd_fed_bear = fed_score < -2.0

    if (usd_tech_bull and usd_rate_bull and usd_fed_bull) or (usd_tech_bear and usd_rate_bear and usd_fed_bear):
        coherence_status = "FULL_ALIGNMENT"
        coherence_label = "完全同調 (テクニカル × 米国債金利 × FedWatch が同一方向)"
        coherence_comment = (
            "テクニカルの勢いと米国長短金利・FedWatchのファンダメンタルズが完全に同じ方向を向いており、"
            "ダマシの少ない高確度なトレンド推論が成立しています。"
        )
    elif (usd_tech_bull and usd_rate_bear) or (usd_tech_bear and usd_rate_bull):
        coherence_status = "MACRO_TECH_CONFLICT"
        coherence_label = "クロスアセット乖離警戒 (チャートモメンタム vs 米国債金利)"
        if usd_tech_bull and usd_rate_bear:
            coherence_comment = (
                "短期チャート(1h)はドル買い優勢ですが、米国債市場では債券買い(利回り低下)や為替との先行乖離が観測されています。"
                "上値追いは利食い売りに押されやすいため、押し目・利回り再上昇の確認が重要になります。"
            )
        else:
            coherence_comment = (
                "短期チャートは軟調な一方、米長短金利は高止まり〜上昇基調を維持しており下値は支えられやすい構造です。"
                "突っ込み売りによる急反発（踏み上げ）リスクに警戒が必要です。"
            )
    else:
        coherence_status = "MIXED_CATALYST"
        coherence_label = "複合材料バランス (金利・テクニカルの綱引き)"
        coherence_comment = (
            "米国債金利の方向性とテクニカル指標が部分的に交錯しており、直近のサポート／レジスタンスや"
            "米金利の節目突破が次の明確なトレンドトリガーとなります。"
        )

    # 2. Macro Rate Insight Narrative
    rate_insight = (
        f"米10年債利回りは **{y10:.3f}%**（過去6ヶ月レンジ上位 **{pct_rank:.0f}%** / 6ヶ月比 **{y10_6m:+.1f}bp**, 1ヶ月比 **{y10_1m:+.1f}bp**, 1週間比 **{y10_1w:+.1f}bp**）、"
        f"短期金利(3M)は **{y3m:.3f}%**（1ヶ月比 **{y3m_1m:+.1f}bp**）。"
        f"イールドカーブ(10Y-3M: **{curve.get('spread_10y_3m', 0):+.3f}%**)は **{curve.get('regime_label', '')}**。"
        f"また20日間のUSD/JPY相関係数は **{corr_20d:+.2f}** で、{div_label}。"
    )

    # 3. Nearest technical levels for conditional scenarios
    nearest_res = sr_levels.get('nearest_res')
    nearest_sup = sr_levels.get('nearest_sup')
    res_str = f"{nearest_res:.{dec}f}" if nearest_res else f"{(curr_price + pred_info['expected_volatility_pips'] * 0.7 * pip_val):.{dec}f}"
    sup_str = f"{nearest_sup:.{dec}f}" if nearest_sup else f"{(curr_price - pred_info['expected_volatility_pips'] * 0.7 * pip_val):.{dec}f}"

    # 4. Conditional Scenarios (Base / Bull / Bear for the selected pair)
    pips_delta = pred_info['estimated_pips_delta']
    margin = pred_info['pips_margin']
    target_p = pred_info['target_price']
    upper_p = pred_info['target_price_upper']
    lower_p = pred_info['target_price_lower']
    direction = pred_info['direction']

    if direction == 'UP':
        base_prob = min(65, max(45, int(pred_info['confidence_pct'] * 0.68)))
        bull_prob = 25
        bear_prob = 100 - base_prob - bull_prob
    elif direction == 'DOWN':
        base_prob = min(65, max(45, int(pred_info['confidence_pct'] * 0.68)))
        bear_prob = 25
        bull_prob = 100 - base_prob - bear_prob
    else:
        base_prob = 50
        bull_prob = 25
        bear_prob = 25

    pair_up_rate_cond = "米10年債利回りの再上昇(TLT下落)" if is_usdjpy else "米10年債利回りの低下(TLT上昇・米国債買い)"
    pair_dn_rate_cond = "米長期金利の反落(米国債買い・TLT上昇)" if is_usdjpy else "米長期金利の上昇(米国債売り・ドル高)"

    scenarios = [
        {
            'name': 'メインシナリオ (AI基本推論)',
            'probability': base_prob,
            'expected_pips': f"{pips_delta:+.1f} Pips",
            'target_price': f"{target_p:.{dec}f}",
            'condition': f"{coherence_label}を背景に、{pred_info['session_name'].split(' ')[0]}の流動性に沿った巡航推移。",
        },
        {
            'name': '上振れシナリオ (Bull Case)',
            'probability': bull_prob,
            'expected_pips': f"{(pips_delta + margin):+.1f} Pips",
            'target_price': f"{upper_p:.{dec}f}",
            'condition': f"直近レジスタンス({res_str})明確上抜け ＋ {pair_up_rate_cond} が同時進行した場合。",
        },
        {
            'name': '下振れシナリオ (Bear Case)',
            'probability': bear_prob,
            'expected_pips': f"{(pips_delta - margin):+.1f} Pips",
            'target_price': f"{lower_p:.{dec}f}",
            'condition': f"直近サポート({sup_str})割れ ＋ {pair_dn_rate_cond} による巻き戻しが発生した場合。",
        },
    ]

    return {
        'coherence_status': coherence_status,
        'coherence_label': coherence_label,
        'coherence_comment': coherence_comment,
        'rate_insight': rate_insight,
        'scenarios': scenarios,
        'div_signal': div_sig,
        'div_label': div_label,
    }


def compute_pips_prediction(
    df: pd.DataFrame,
    summary: dict,
    fedwatch: dict,
    news_summary: dict,
    target_hours: float = 5.5,
    pair: str = 'USD/JPY',
    base_time: datetime = None,
    treasury: dict = None
) -> dict:
    """
    5-Factor institutional predictive model for 5-6 hours forecast:
    1. Technical Analysis (Regime-adaptive MA/Ichimoku/ADX/Oscillators/PA): ±35 pt
    2. US Short/Long-Term Treasury Yields & Bond Flow Dynamics: ±25 pt
    3. CME FedWatch Monetary Policy Expectations: ±20 pt
    4. FX News Sentiment: ±10 pt
    5. Short-term 6h Price Momentum: ±10 pt
    """
    if base_time is None:
        base_time = datetime.now(ZoneInfo('Asia/Tokyo'))
    elif base_time.tzinfo is None:
        base_time = base_time.replace(tzinfo=ZoneInfo('Asia/Tokyo'))

    if treasury is None:
        treasury = {
            'us_bias_score': 0.0,
            'yields': {'3M': 4.2, '5Y': 4.6, '10Y': 4.8, '30Y': 5.1},
            'changes_bp': {},
            'curve': {},
            'bonds': {},
            'fx_linkage': {},
            'positioning': {},
            'narrative': ''
        }

    curr_price = summary['current_price']
    pip_val = summary['pip_value']
    is_usdjpy = (pair == 'USD/JPY')

    # 1. Base Volatility from 14-period 1H ATR
    latest_atr = df['ATR14'].iloc[-1] if 'ATR14' in df.columns else (curr_price * 0.0015)
    if pd.isna(latest_atr) or latest_atr <= 0:
        latest_atr = curr_price * 0.0015

    session_name, vol_mult = analyze_market_hours(base_time)

    # Scaling ATR by sqrt(target_hours) as standard diffusion
    expected_range_price = latest_atr * math.sqrt(target_hours) * vol_mult
    expected_range_pips = expected_range_price / pip_val

    # 2. Advanced Technical Diagnostics
    tech_diag = get_advanced_technical_summary(df, curr_price)
    sr_levels = find_support_resistance(df)
    latest = df.iloc[-1]

    # --- Factor 1: Technical Score (-35 to +35 in USD terms; for JPY/USD, note chart is JPY/USD!) ---
    # IMPORTANT: `df` contains prices of `pair` (USD/JPY or JPY/USD).
    # So `raw_pair_tech` reflects bullish/bearish for `pair`.
    # We convert `raw_pair_tech` into USD-basis `tech_score` so all 5 factors are unified in USD terms!
    raw_pair_tech = 0.0
    tech_details = []

    regime = tech_diag.get('regime', 'DEVELOPING_TREND')
    is_strong_trend = (regime in ['STRONG_UPTREND', 'STRONG_DOWNTREND'])

    # A. Moving Averages Trend
    ma_bullish_count = 0
    if 'SMA20' in df.columns and curr_price > latest['SMA20']:
        ma_bullish_count += 1
    if 'SMA50' in df.columns and curr_price > latest['SMA50']:
        ma_bullish_count += 1
    if 'EMA12' in df.columns and 'EMA26' in df.columns and latest['EMA12'] > latest['EMA26']:
        ma_bullish_count += 1

    if ma_bullish_count == 3:
        raw_pair_tech += 9.0
        tech_details.append("移動平均線パーフェクトオーダー(強気整列)")
    elif ma_bullish_count >= 2:
        raw_pair_tech += 4.5
    elif ma_bullish_count == 0:
        raw_pair_tech -= 9.0
        tech_details.append("移動平均線パーフェクトオーダー(弱気整列)")
    else:
        raw_pair_tech -= 4.5

    # B. Ichimoku Kinko Hyo
    ichimoku_pos = tech_diag.get('ichimoku_pos')
    if ichimoku_pos == 'ABOVE_CLOUD':
        raw_pair_tech += 5.5
        tech_details.append("一目均衡表: 雲の上で推移(強力な支持帯)")
    elif ichimoku_pos == 'BELOW_CLOUD':
        raw_pair_tech -= 5.5
        tech_details.append("一目均衡表: 雲の下で推移(上値重い抵抗帯)")

    if tech_diag.get('tenkan', 0) > tech_diag.get('kijun', 0):
        raw_pair_tech += 3.5
    else:
        raw_pair_tech -= 3.5

    # C. ADX & DMI
    adx_val = tech_diag.get('adx', 20.0)
    plus_di = tech_diag.get('plus_di', 20.0)
    minus_di = tech_diag.get('minus_di', 20.0)

    if is_strong_trend:
        if plus_di > minus_di:
            raw_pair_tech += 7.0
            tech_details.append(f"ADX {adx_val:.1f}: 強力な上昇トレンド発生中(+DI優勢)")
        else:
            raw_pair_tech -= 7.0
            tech_details.append(f"ADX {adx_val:.1f}: 強力な下降トレンド発生中(-DI優勢)")

    # D. Oscillators (RSI & Slow Stochastics) - Regime-Adaptive
    rsi_val = latest.get('RSI14', 50.0)
    stoch_k = tech_diag.get('stoch_k', 50.0)
    stoch_d = tech_diag.get('stoch_d', 50.0)

    if is_strong_trend:
        if plus_di > minus_di:
            if rsi_val >= 55.0:
                raw_pair_tech += 4.0
            if stoch_k > stoch_d:
                raw_pair_tech += 3.5
        else:
            if rsi_val <= 45.0:
                raw_pair_tech -= 4.0
            if stoch_k < stoch_d:
                raw_pair_tech -= 3.5
    else:
        if rsi_val > 70.0:
            raw_pair_tech -= 6.0
            tech_details.append("RSI 70超(過熱・短期反落警戒)")
        elif rsi_val < 30.0:
            raw_pair_tech += 6.0
            tech_details.append("RSI 30未満(売られすぎ・自律反発期待)")
        elif rsi_val > 52.0:
            raw_pair_tech += 2.5
        elif rsi_val < 48.0:
            raw_pair_tech -= 2.5

        if stoch_k > 80.0:
            raw_pair_tech -= 4.0
        elif stoch_k < 20.0:
            raw_pair_tech += 4.0
        elif (stoch_k > stoch_d) and (stoch_k < 75.0):
            raw_pair_tech += 3.5
        elif (stoch_k < stoch_d) and (stoch_k > 25.0):
            raw_pair_tech -= 3.5

    # E. MACD
    macd_hist = latest.get('MACD_Hist', 0.0)
    if not pd.isna(macd_hist):
        raw_pair_tech += 4.5 if macd_hist > 0 else -4.5

    # F. Bollinger Bandwalk
    bb_state = tech_diag.get('bb_state')
    if bb_state == 'BANDWALK_UP':
        raw_pair_tech += 3.5
        tech_details.append("ボリンジャーバンド: 上方バンドウォーク継続")
    elif bb_state == 'BANDWALK_DOWN':
        raw_pair_tech -= 3.5
        tech_details.append("ボリンジャーバンド: 下方バンドウォーク継続")

    # G. Price Action
    pa = tech_diag.get('price_action', {})
    if pa.get('score_bias', 0.0) != 0.0:
        raw_pair_tech += pa['score_bias'] * 0.85
        tech_details.append(f"ローソク足形状: {pa['pattern']}")

    raw_pair_tech = max(-35.0, min(35.0, raw_pair_tech))
    # Unify into USD-bias terms for composite_usd_score
    tech_score = raw_pair_tech if is_usdjpy else -raw_pair_tech

    # --- Factor 2: US Long/Short Interest Rates & Treasury Dynamics (-25 to +25) ---
    treasury_bias = treasury.get('us_bias_score', 0.0)
    treasury_score = max(-25.0, min(25.0, treasury_bias * 25.0))

    # --- Factor 3: CME FedWatch Monetary Policy Score (-20 to +20) ---
    fed_bias = fedwatch.get('us_bias_score', 0.0)
    fed_score = max(-20.0, min(20.0, fed_bias * 20.0))

    # --- Factor 4: News Sentiment Score (-10 to +10) ---
    news_bias = news_summary.get('avg_score', 0.0)
    news_score = max(-10.0, min(10.0, news_bias * 10.0))

    # --- Factor 5: Short-term 6h Price Momentum (-10 to +10 in USD terms) ---
    raw_pair_momentum = 0.0
    if len(df) >= 7:
        past_6h_change = float((curr_price - df['Close'].iloc[-7]) / pip_val)
        raw_pair_momentum = max(-10.0, min(10.0, past_6h_change * 0.25))
    momentum_score = float(raw_pair_momentum if is_usdjpy else -raw_pair_momentum)

    # Total USD Composite Bias (-100 to +100)
    composite_usd_score = tech_score + treasury_score + fed_score + news_score + momentum_score
    composite_usd_score = max(-100.0, min(100.0, composite_usd_score))

    # Convert to selected pair bias
    pair_composite_score = composite_usd_score if is_usdjpy else -composite_usd_score
    norm_weight = pair_composite_score / 100.0

    # Determine Direction
    if norm_weight >= 0.16:
        direction = 'UP'
        direction_label = '上昇優勢 (UP)'
        direction_color = '#00E676'
        direction_arrow = '▲'
    elif norm_weight <= -0.16:
        direction = 'DOWN'
        direction_label = '下落優勢 (DOWN)'
        direction_color = '#FF5252'
        direction_arrow = '▼'
    else:
        direction = 'NEUTRAL'
        direction_label = 'もみ合い / レンジ (NEUTRAL)'
        direction_color = '#FFD700'
        direction_arrow = '▶'

    # Expected Pips calculation
    drift_factor = 0.62 if is_strong_trend else 0.55
    estimated_pips_delta = norm_weight * expected_range_pips * drift_factor
    if direction == 'NEUTRAL':
        estimated_pips_delta = norm_weight * (expected_range_pips * 0.22)

    pips_margin = expected_range_pips * 0.42
    target_price = curr_price + (estimated_pips_delta * pip_val)
    target_price_upper = curr_price + ((estimated_pips_delta + pips_margin) * pip_val)
    target_price_lower = curr_price + ((estimated_pips_delta - pips_margin) * pip_val)

    # Confidence calculation across Technical, US Treasury, FedWatch
    core_aligned = (
        (tech_score > 0 and treasury_score >= 0 and fed_score >= 0) or
        (tech_score < 0 and treasury_score <= 0 and fed_score <= 0)
    )
    tech_rate_conflict = (tech_score > 6 and treasury_score < -4) or (tech_score < -6 and treasury_score > 4)

    base_conf = 62 + abs(norm_weight) * 28
    if core_aligned:
        base_conf += 7
    if is_strong_trend:
        base_conf += 4
    if tech_rate_conflict:
        base_conf -= 6
    confidence_pct = min(94, max(52, int(base_conf)))

    # Risk-Reward entry / stop / tp recommendations
    if direction == 'UP':
        recommended_action = '買い (BUY / ロング)'
        take_profit_pips = round(abs(estimated_pips_delta) + pips_margin * 0.5, 1)
        stop_loss_pips = round(pips_margin * 0.75, 1)
        tp_price = curr_price + (take_profit_pips * pip_val)
        sl_price = curr_price - (stop_loss_pips * pip_val)
    elif direction == 'DOWN':
        recommended_action = '売り (SELL / ショート)'
        take_profit_pips = round(abs(estimated_pips_delta) + pips_margin * 0.5, 1)
        stop_loss_pips = round(pips_margin * 0.75, 1)
        tp_price = curr_price - (take_profit_pips * pip_val)
        sl_price = curr_price + (stop_loss_pips * pip_val)
    else:
        recommended_action = '様子見 (レンジ逆張り / 押し目待ち)'
        take_profit_pips = round(expected_range_pips * 0.5, 1)
        stop_loss_pips = round(expected_range_pips * 0.4, 1)
        tp_price = curr_price + (take_profit_pips * pip_val)
        sl_price = curr_price - (stop_loss_pips * pip_val)

    target_time = base_time + timedelta(hours=target_hours)

    pred_core = {
        'target_hours': target_hours,
        'base_time': base_time,
        'target_time': target_time,
        'base_time_str': base_time.strftime('%H:%M JST (%m/%d)'),
        'target_time_str': target_time.strftime('%H:%M JST (%m/%d)'),
        'pair': pair,
        'curr_price': curr_price,
        'direction': direction,
        'direction_label': direction_label,
        'direction_color': direction_color,
        'direction_arrow': direction_arrow,
        'estimated_pips_delta': round(estimated_pips_delta, 1),
        'pips_margin': round(pips_margin, 1),
        'min_pips_delta': round(estimated_pips_delta - pips_margin, 1),
        'max_pips_delta': round(estimated_pips_delta + pips_margin, 1),
        'target_price': target_price,
        'target_price_upper': target_price_upper,
        'target_price_lower': target_price_lower,
        'expected_volatility_pips': round(expected_range_pips, 1),
        'confidence_pct': confidence_pct,
        'session_name': session_name,
        'recommended_action': recommended_action,
        'take_profit_pips': take_profit_pips,
        'stop_loss_pips': stop_loss_pips,
        'tp_price': tp_price,
        'sl_price': sl_price,
    }

    # Build Cross-Asset AI Reasoning & Probabilistic Scenarios
    ai_reasoning = _build_cross_asset_reasoning(
        tech_score=tech_score,
        treasury_score=treasury_score,
        fed_score=fed_score,
        news_score=news_score,
        momentum_score=momentum_score,
        tech_diag=tech_diag,
        treasury=treasury,
        sr_levels=sr_levels,
        summary=summary,
        pred_info=pred_core,
        is_usdjpy=is_usdjpy
    )

    # Detailed qualitative rationale builder
    reasons = []
    pair_tech_score = raw_pair_tech
    t_dir = '強気(買いシグナル)' if pair_tech_score > 0 else ('弱気(売りシグナル)' if pair_tech_score < 0 else '中立')
    reasons.append(f"【高度テクニカル (USD寄与 {tech_score:+.1f}pt)】{tech_diag.get('regime_label', '')}。{pair}は{t_dir}。")
    if tech_details:
        reasons.append("【チャート構造根拠】" + " / ".join(tech_details[:3]))

    yields = treasury.get('yields', {})
    chg = treasury.get('changes_bp', {})
    curve = treasury.get('curve', {})
    reasons.append(
        f"【米国長短金利・米国債 (USD寄与 {treasury_score:+.1f}pt)】"
        f"米10年債 {yields.get('10Y', 0):.3f}% (1W: {chg.get('10Y_1w', 0):+.1f}bp / 6M: {chg.get('10Y_6m', 0):+.1f}bp)、"
        f"米3M {yields.get('3M', 0):.3f}%。{curve.get('regime_label', '')}。"
    )
    if ai_reasoning.get('div_label'):
        reasons.append(f"【金利×為替 相関推論】{ai_reasoning['div_label']}")

    reasons.append(f"【FedWatch金利観測 (USD寄与 {fed_score:+.1f}pt)】次回FOMCスタンス: 『{fedwatch.get('stance', '中立')}』。")

    if abs(news_score) > 2.0:
        n_dir = 'ドル高・円安優勢' if news_score > 0 else 'ドル安・円高優勢'
        reasons.append(f"【為替ニュース動向 (USD寄与 {news_score:+.1f}pt)】ヘッドライン感情: 『{n_dir}』。")

    reasons.append(f"【市場流動性 & ATR】{session_name}。1h-ATR({latest_atr:.{summary['decimal_places']}f})基準で{target_hours}h想定幅は約±{expected_range_pips:.1f} Pips。")

    pred_core.update({
        'tech_diag': tech_diag,
        'ai_reasoning': ai_reasoning,
        'scores': {
            'technical': round(tech_score, 1),
            'treasury': round(treasury_score, 1),
            'fedwatch': round(fed_score, 1),
            'news': round(news_score, 1),
            'momentum': round(momentum_score, 1),
            'composite_usd': round(composite_usd_score, 1),
            'composite_pair': round(pair_composite_score, 1)
        },
        'reasons': reasons
    })
    return pred_core


def generate_llm_insight(
    pred: dict,
    summary: dict,
    fedwatch: dict,
    news_items: list[dict],
    treasury: dict = None,
    api_key: str = None
) -> str:
    """
    Generates an expert macro-strategist forecast report synthesizing
    US Treasury yield trajectories, yield curve regime, FedWatch, News, and Technicals.
    """
    pair = pred['pair']
    target_hours = pred['target_hours']
    curr_price = pred['curr_price']
    pips = pred['estimated_pips_delta']
    direction = pred['direction_label']
    tech_diag = pred.get('tech_diag', {})
    ai_reasoning = pred.get('ai_reasoning', {})
    scores = pred.get('scores', {})

    if treasury is None:
        treasury = {}
    yields = treasury.get('yields', {})
    chg = treasury.get('changes_bp', {})
    curve = treasury.get('curve', {})
    bonds = treasury.get('bonds', {})
    fx_link = treasury.get('fx_linkage', {})
    pos = treasury.get('positioning', {})

    news_snippets = "\n".join([f"- {n['title']} ({n['source']})" for n in news_items[:5]])

    # Try Gemini if key is provided or present in environment
    gemini_key = api_key or os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY')
    if gemini_key:
        try:
            import google.generativeai as genai
            genai.configure(api_key=gemini_key)
            model = genai.GenerativeModel('gemini-2.5-flash')

            prompt = f"""
あなたは機関投資家向けFXチーフマクロストラテジスト兼クオンツアナリストです。
以下の実データ（米国長短金利・米国債の過去推移、イールドカーブ構造、USD/JPYとの相関係数と乖離、一目均衡表・ADX・オシレーター、CME FedWatch、最新ニュース速報、5因子推論モデル結果）を統合的に読み解き、
今後 {target_hours}時間後の {pair} の精密な相場推論レポートを作成してください。

【1. 対象市場・統計推論データ】
- 通貨ペア: {pair} / 現在レート: {curr_price:.{summary['decimal_places']}f}
- 予測ホライズン: {target_hours}時間後 ({pred['target_time_str']})
- 5因子モデル推論: {direction}, 予想変動={pips:+.1f} Pips (想定レンジ: {pred['min_pips_delta']:+.1f}〜{pred['max_pips_delta']:+.1f} Pips), 信頼度={pred['confidence_pct']}%
- 各因子寄与度 (USD基準): テクニカル={scores.get('technical', 0):+.1f}pt, 米国長短金利・国債={scores.get('treasury', 0):+.1f}pt, FedWatch={scores.get('fedwatch', 0):+.1f}pt, ニュース={scores.get('news', 0):+.1f}pt, モメンタム={scores.get('momentum', 0):+.1f}pt
- クロスアセット整合性判定: {ai_reasoning.get('coherence_label', '')}

【2. 米国長短金利 & 米国債の歴史的推移データ】
- 3ヶ月短期金利(^IRX): {yields.get('3M', 0):.3f}% (1W: {chg.get('3M_1w', 0):+.1f}bp / 1M: {chg.get('3M_1m', 0):+.1f}bp / 6M: {chg.get('3M_6m', 0):+.1f}bp)
- 5年中長期金利(^FVX): {yields.get('5Y', 0):.3f}% (1W: {chg.get('5Y_1w', 0):+.1f}bp / 1M: {chg.get('5Y_1m', 0):+.1f}bp)
- 10年長期金利(^TNX): {yields.get('10Y', 0):.3f}% (1D: {chg.get('10Y_1d', 0):+.1f}bp / 1W: {chg.get('10Y_1w', 0):+.1f}bp / 1M: {chg.get('10Y_1m', 0):+.1f}bp / 3M: {chg.get('10Y_3m', 0):+.1f}bp / 6M: {chg.get('10Y_6m', 0):+.1f}bp)
- 10年債利回りの過去6ヶ月位置: 下限{pos.get('10Y_min_6m', 0):.2f}% 〜 上限{pos.get('10Y_max_6m', 0):.2f}% の上位 {pos.get('10Y_pct_rank', 50):.0f}%
- 30年超長期金利(^TYX): {yields.get('30Y', 0):.3f}%
- イールドカーブ(10Y-3Mスプレッド): {curve.get('spread_10y_3m', 0):+.3f}% ({curve.get('shape', '')}) | レジーム: {curve.get('regime_label', '')}
- 米国債価格/先物: TLT={bonds.get('TLT_price', 0)} (1W: {bonds.get('TLT_1w_pct', 0):+.2f}%, 1M: {bonds.get('TLT_1m_pct', 0):+.2f}%), 10年債先物ZN=F 1D: {bonds.get('ZN_1d_pct', 0):+.2f}%, 2年債先物ZT=F 1D: {bonds.get('ZT_1d_pct', 0):+.2f}% ({bonds.get('flow_label', '')})
- USD/JPYとの連動性: 20日相関={fx_link.get('corr_20d', 0):+.2f}, 60日相関={fx_link.get('corr_60d', 0):+.2f} | {fx_link.get('divergence_label', '')}

【3. テクニカル & FedWatch & ニュース】
- 相場レジーム: {tech_diag.get('regime_label', '')} ({tech_diag.get('regime_desc', '')})
- 一目均衡表: {tech_diag.get('ichimoku_pos_label', '')}, {tech_diag.get('tk_cross_label', '')}
- オシレーター: {tech_diag.get('stoch_status', '')} / {tech_diag.get('bb_state_label', '')}
- CME FedWatch次回会合({fedwatch.get('next_meeting_date')}): 据置={fedwatch.get('hold_prob')}%, 利下げ={fedwatch.get('cut_prob')}%, 利上げ={fedwatch.get('hike_prob')}%
- セッション: {pred['session_name']}
- ヘッドライン:
{news_snippets}

【出力構成】
1. 【{target_hours}時間後 AIエグゼクティブ結論】（方向性、ターゲット価格、各因子の整合性評価）
2. 【米国長短金利・米国債推移からのマクロ推論】（過去6ヶ月〜直近1週間の金利軌道、イールドカーブのスティープ/フラット解釈、TLT/先物需給、金利と為替の乖離・キャッチアップ余地の深掘り）
3. 【テクニカル構造 & FedWatchの織り込み】（一目均衡表・ADXとFOMC期待の噛み合い）
4. 【シナリオ分岐 & 戦術プラン】（メイン／上振れ／下振れ条件とTP・SL管理）
論理的かつ洞察に富んだ日本語で記述してください。
"""
            response = model.generate_content(prompt)
            if response and response.text:
                return response.text
        except Exception:
            pass

    # Built-in Intelligent Multi-Factor AI Strategist Report Generator
    scenarios_md = "\n".join([
        f"- **{sc['name']} (確率目安 {sc['probability']}%)**: 目標 **{sc['target_price']}** ({sc['expected_pips']}) — {sc['condition']}"
        for sc in ai_reasoning.get('scenarios', [])
    ])

    report_lines = [
        f"### 🎯 【{target_hours}時間後 AI総合推論サマリー】",
        f"- **分析起点**: {pred['base_time_str']} ➡️ **到達目標時刻**: **{pred['target_time_str']}**",
        f"- **推論方向**: **{direction}** | **推定変動幅**: **{pips:+.1f} Pips** (想定レンジ: **{pred['min_pips_delta']:+.1f} 〜 {pred['max_pips_delta']:+.1f} Pips**)",
        f"- **予想ターゲット価格**: **{pred['target_price']:.{summary['decimal_places']}f}** | **モデル信頼度**: **{pred['confidence_pct']}%**",
        f"- **クロスアセット整合性**: **{ai_reasoning.get('coherence_label', '')}** — {ai_reasoning.get('coherence_comment', '')}",
        "",
        "### 🇺🇸 【米国長短金利・米国債推移のAI解読】",
        f"- {treasury.get('narrative', '')}",
        f"- **米国債需給 & 先物フロー**: 長期国債ETF(TLT)は週間 **{bonds.get('TLT_1w_pct', 0):+.2f}%** / 月間 **{bonds.get('TLT_1m_pct', 0):+.2f}%**、10年債先物(ZN=F)直近 **{bonds.get('ZN_1d_pct', 0):+.2f}%**、2年債先物(ZT=F)直近 **{bonds.get('ZT_1d_pct', 0):+.2f}%**。判定: **{bonds.get('flow_label', '')}**。",
        f"- **金利×為替 相関・乖離推論**: 過去20日のUSD/JPYと米10年債利回りの相関係数は **{fx_link.get('corr_20d', 0):+.2f}**。{fx_link.get('divergence_label', '')}（米国債因子USD寄与度: **{scores.get('treasury', 0):+.1f} pt**）。",
        "",
        "### 🏛️ 【CME FedWatch & 高度テクニカル構造】",
        f"- **FOMC織り込み ({fedwatch.get('next_meeting_date', '未定')})**: 据置 **{fedwatch.get('hold_prob')}%** / 利下げ **{fedwatch.get('cut_prob')}%** / 利上げ **{fedwatch.get('hike_prob')}%** — {fedwatch.get('stance')}",
        f"- **相場レジーム & 一目均衡表**: **{tech_diag.get('regime_label', '')}** / **{tech_diag.get('ichimoku_pos_label', '')}** ({tech_diag.get('tk_cross_label', '')})",
        f"- **オシレーター**: {tech_diag.get('stoch_status', '')} / {tech_diag.get('bb_state_label', '')}",
        "",
        "### 🔀 【AI 条件付きシナリオ分岐 & トレード戦略】",
        scenarios_md,
        "",
        f"- **推奨アクション**: **{pred['recommended_action']}** | **利確(TP)**: `+{pred['take_profit_pips']} Pips` ({pred['tp_price']:.{summary['decimal_places']}f}) / **損切り(SL)**: `-{pred['stop_loss_pips']} Pips` ({pred['sl_price']:.{summary['decimal_places']}f})"
    ]

    return "\n".join(report_lines)
