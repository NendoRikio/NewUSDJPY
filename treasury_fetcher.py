"""
US Treasury & Interest Rate Dynamics Fetcher and Analyzer.
Fetches historical and real-time data for US short-term, mid-term, long-term,
and ultra-long Treasury yields (^IRX, ^FVX, ^TNX, ^TYX), Treasury Bond ETFs (SHY, IEF, TLT),
Treasury Futures (ZT=F, ZN=F), Dollar Index (DX-Y.NYB), and USD/JPY (USDJPY=X).

Analyzes yield curve regimes (steepening/flattening), historical percentile positioning,
bond price flows, rolling correlation with USD/JPY, and yield-FX divergence.
"""
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import yfinance as yf


RATE_TICKERS = {
    '3M': '^IRX',       # 13-Week Treasury Bill (短期金利)
    '5Y': '^FVX',       # 5-Year Treasury Yield (中期金利)
    '10Y': '^TNX',      # 10-Year Treasury Yield (長期金利)
    '30Y': '^TYX',      # 30-Year Treasury Yield (超長期金利)
}

BOND_TICKERS = {
    'SHY': 'SHY',       # 1-3 Year Treasury Bond ETF
    'IEF': 'IEF',       # 7-10 Year Treasury Bond ETF
    'TLT': 'TLT',       # 20+ Year Treasury Bond ETF
    'ZT=F': 'ZT=F',     # 2-Year T-Note Futures
    'ZN=F': 'ZN=F',     # 10-Year T-Note Futures
}

FX_MACRO_TICKERS = {
    'USDJPY': 'USDJPY=X',
    'DXY': 'DX-Y.NYB',
}


def _safe_series_change(series: pd.Series, lookback: int) -> float:
    """Returns value change over lookback trading days (last - prior)."""
    s = series.dropna()
    if len(s) < 2:
        return 0.0
    idx = max(0, len(s) - 1 - lookback)
    return float(s.iloc[-1] - s.iloc[idx])


def _safe_pct_change(series: pd.Series, lookback: int) -> float:
    """Returns percentage change over lookback trading days."""
    s = series.dropna()
    if len(s) < 2:
        return 0.0
    idx = max(0, len(s) - 1 - lookback)
    base = float(s.iloc[idx])
    if base == 0:
        return 0.0
    return float(((s.iloc[-1] - base) / base) * 100.0)


def fetch_treasury_analysis(period: str = '6mo') -> dict:
    """
    Fetches 6-month daily history of US rates, Treasury bonds, DXY, and USD/JPY,
    and performs multi-horizon macro & yield-curve analysis.
    """
    all_symbols = (
        list(RATE_TICKERS.values())
        + list(BOND_TICKERS.values())
        + list(FX_MACRO_TICKERS.values())
    )

    try:
        raw = yf.download(
            all_symbols,
            period=period,
            interval='1d',
            progress=False,
            auto_adjust=False
        )
        if isinstance(raw.columns, pd.MultiIndex):
            close_df = raw['Close'].copy()
        else:
            close_df = raw[['Close']].copy()
    except Exception as e:
        return _build_fallback_treasury(str(e))

    if close_df.empty:
        return _build_fallback_treasury("Empty dataset returned from Yahoo Finance")

    # Normalize index to tz-naive date
    if close_df.index.tz is not None:
        close_df.index = close_df.index.tz_localize(None)
    close_df = close_df.sort_index().ffill()

    # Build clean named DataFrame for yields & bonds
    rates_df = pd.DataFrame(index=close_df.index)
    for label, sym in RATE_TICKERS.items():
        if sym in close_df.columns:
            rates_df[label] = close_df[sym]

    bonds_df = pd.DataFrame(index=close_df.index)
    for label, sym in BOND_TICKERS.items():
        if sym in close_df.columns:
            bonds_df[label] = close_df[sym]

    macro_df = pd.DataFrame(index=close_df.index)
    for label, sym in FX_MACRO_TICKERS.items():
        if sym in close_df.columns:
            macro_df[label] = close_df[sym]

    # Validate core yield series
    y3m = rates_df['3M'].dropna() if '3M' in rates_df.columns else pd.Series(dtype=float)
    y5y = rates_df['5Y'].dropna() if '5Y' in rates_df.columns else pd.Series(dtype=float)
    y10y = rates_df['10Y'].dropna() if '10Y' in rates_df.columns else pd.Series(dtype=float)
    y30y = rates_df['30Y'].dropna() if '30Y' in rates_df.columns else pd.Series(dtype=float)

    if y10y.empty or y3m.empty:
        return _build_fallback_treasury("Core US Treasury yield series (^TNX / ^IRX) unavailable")

    curr_3m = float(y3m.iloc[-1])
    curr_5y = float(y5y.iloc[-1]) if not y5y.empty else curr_3m
    curr_10y = float(y10y.iloc[-1])
    curr_30y = float(y30y.iloc[-1]) if not y30y.empty else curr_10y

    # Yield changes in basis points (1% = 100 bp)
    chg_10y_1d_bp = round(_safe_series_change(y10y, 1) * 100, 1)
    chg_10y_1w_bp = round(_safe_series_change(y10y, 5) * 100, 1)
    chg_10y_1m_bp = round(_safe_series_change(y10y, 20) * 100, 1)
    chg_10y_3m_bp = round(_safe_series_change(y10y, 60) * 100, 1)
    chg_10y_6m_bp = round(_safe_series_change(y10y, len(y10y) - 1) * 100, 1)

    chg_3m_1d_bp = round(_safe_series_change(y3m, 1) * 100, 1)
    chg_3m_1w_bp = round(_safe_series_change(y3m, 5) * 100, 1)
    chg_3m_1m_bp = round(_safe_series_change(y3m, 20) * 100, 1)
    chg_3m_3m_bp = round(_safe_series_change(y3m, 60) * 100, 1)
    chg_3m_6m_bp = round(_safe_series_change(y3m, len(y3m) - 1) * 100, 1)

    chg_5y_1w_bp = round(_safe_series_change(y5y, 5) * 100, 1) if not y5y.empty else 0.0
    chg_5y_1m_bp = round(_safe_series_change(y5y, 20) * 100, 1) if not y5y.empty else 0.0
    chg_30y_1w_bp = round(_safe_series_change(y30y, 5) * 100, 1) if not y30y.empty else 0.0
    chg_30y_1m_bp = round(_safe_series_change(y30y, 20) * 100, 1) if not y30y.empty else 0.0

    # Historical positioning (6M min/max/percentile for 10Y and 3M)
    y10_min, y10_max = float(y10y.min()), float(y10y.max())
    y10_pct_rank = ((curr_10y - y10_min) / (y10_max - y10_min) * 100.0) if y10_max > y10_min else 50.0
    y10_sma20 = float(y10y.rolling(20).mean().iloc[-1]) if len(y10y) >= 20 else curr_10y
    y10_sma50 = float(y10y.rolling(50).mean().iloc[-1]) if len(y10y) >= 50 else curr_10y

    y3m_min, y3m_max = float(y3m.min()), float(y3m.max())
    y3m_pct_rank = ((curr_3m - y3m_min) / (y3m_max - y3m_min) * 100.0) if y3m_max > y3m_min else 50.0

    # Yield Curve Spreads
    rates_df['Spread_10Y_3M'] = rates_df['10Y'] - rates_df['3M']
    if '5Y' in rates_df.columns:
        rates_df['Spread_10Y_5Y'] = rates_df['10Y'] - rates_df['5Y']
    else:
        rates_df['Spread_10Y_5Y'] = 0.0

    spread_10_3m = curr_10y - curr_3m
    spread_10_3m_1m_chg_bp = round(_safe_series_change(rates_df['Spread_10Y_3M'], 20) * 100, 1)
    spread_10_3m_1w_chg_bp = round(_safe_series_change(rates_df['Spread_10Y_3M'], 5) * 100, 1)
    spread_10_5y = curr_10y - curr_5y

    # Classify Yield Curve Regime (based on 1M / 1W shifts in 10Y vs 3M)
    # Using 1W (5 trading days) and 1M (20 trading days) blended momentum
    short_shift = 0.6 * chg_3m_1w_bp + 0.4 * (chg_3m_1m_bp / 4.0)
    long_shift = 0.6 * chg_10y_1w_bp + 0.4 * (chg_10y_1m_bp / 4.0)

    if spread_10_3m < -0.05:
        curve_shape = "逆イールド (Inverted)"
    elif spread_10_3m > 0.15:
        curve_shape = "順イールド (Normal)"
    else:
        curve_shape = "フラット (Flat)"

    if long_shift > 2.0 and short_shift > 2.0 and abs(long_shift - short_shift) <= 2.0:
        curve_regime = "PARALLEL_BEAR_SHIFT"
        curve_regime_label = "パラレル・ベア・シフト (長短金利の全面上昇)"
        curve_regime_desc = "短期金利・長期金利が足並みを揃えて上昇。金融引き締め警戒とインフレ・タームプレミアムが重なり、最も力強いドル高・円安地合いを形成。"
    elif long_shift < -2.0 and short_shift < -2.0 and abs(long_shift - short_shift) <= 2.0:
        curve_regime = "PARALLEL_BULL_SHIFT"
        curve_regime_label = "パラレル・ブル・シフト (長短金利の全面低下)"
        curve_regime_desc = "短期・長期ともに利回り低下（米国債全面高）。FRB利下げ織り込みと安全資産逃避が重なり、強いドル安・円高圧力が働く局面。"
    elif long_shift > 2.0 and long_shift > short_shift + 1.5:
        curve_regime = "BEAR_STEEPENING"
        curve_regime_label = "ベア・スティープニング (長期金利主導の上昇)"
        curve_regime_desc = "長期債売り・インフレ期待や財政懸念による長期金利の急上昇。日米長期金利差拡大でドル買いが働きやすい局面。"
    elif short_shift > 2.0 and short_shift >= long_shift:
        curve_regime = "BEAR_FLATTENING"
        curve_regime_label = "ベア・フラットニング (短期金利主導の上昇)"
        curve_regime_desc = "FRBのタカ派姿勢や利下げ後退を織り込み短期金利が上昇。最もストレートにドル高・円安圧力が強まる環境。"
    elif long_shift < -2.0 and long_shift < short_shift - 1.5:
        curve_regime = "BULL_FLATTENING"
        curve_regime_label = "ブル・フラットニング (長期金利低下・債券買い)"
        curve_regime_desc = "景気減速懸念やリスク回避で長期米国債が買われ利回りが低下。ドル売り・円買い圧力が強まりやすい環境。"
    elif short_shift < -2.0 and short_shift <= long_shift:
        curve_regime = "BULL_STEEPENING"
        curve_regime_label = "ブル・スティープニング (短期金利主導の低下)"
        curve_regime_desc = "FRBの利下げ加速織り込みで短期金利が低下。日米金利差縮小から強力なドル安・円高要因になりやすい局面。"
    else:
        curve_regime = "STABLE"
        curve_regime_label = "金利バランス均衡 (レンジ推移)"
        curve_regime_desc = "長短金利ともに直近は大きな方向感に乏しく、他要因（テクニカル・FOMCヘッドライン）に反応しやすい状態。"

    # Bond ETF & Futures flows
    tlt_s = bonds_df['TLT'].dropna() if 'TLT' in bonds_df.columns else pd.Series(dtype=float)
    ief_s = bonds_df['IEF'].dropna() if 'IEF' in bonds_df.columns else pd.Series(dtype=float)
    shy_s = bonds_df['SHY'].dropna() if 'SHY' in bonds_df.columns else pd.Series(dtype=float)
    zn_s = bonds_df['ZN=F'].dropna() if 'ZN=F' in bonds_df.columns else pd.Series(dtype=float)
    zt_s = bonds_df['ZT=F'].dropna() if 'ZT=F' in bonds_df.columns else pd.Series(dtype=float)

    tlt_curr = float(tlt_s.iloc[-1]) if not tlt_s.empty else 0.0
    tlt_1w_pct = round(_safe_pct_change(tlt_s, 5), 2)
    tlt_1m_pct = round(_safe_pct_change(tlt_s, 20), 2)
    tlt_3m_pct = round(_safe_pct_change(tlt_s, 60), 2)

    ief_curr = float(ief_s.iloc[-1]) if not ief_s.empty else 0.0
    ief_1w_pct = round(_safe_pct_change(ief_s, 5), 2)
    ief_1m_pct = round(_safe_pct_change(ief_s, 20), 2)

    shy_curr = float(shy_s.iloc[-1]) if not shy_s.empty else 0.0
    shy_1w_pct = round(_safe_pct_change(shy_s, 5), 2)
    shy_1m_pct = round(_safe_pct_change(shy_s, 20), 2)

    zn_1d_pct = round(_safe_pct_change(zn_s, 1), 2)
    zn_1w_pct = round(_safe_pct_change(zn_s, 5), 2)
    zt_1d_pct = round(_safe_pct_change(zt_s, 1), 2)
    zt_1w_pct = round(_safe_pct_change(zt_s, 5), 2)

    # Bond price interpretation (Note: Bond Price UP = Yield DOWN = USD Bearish)
    if tlt_1w_pct > 0.8 and ief_1w_pct > 0.3:
        bond_flow_label = "米国債買い優勢 (利回り低下圧力 → ドル上値抑制)"
    elif tlt_1w_pct < -0.8 and ief_1w_pct < -0.3:
        bond_flow_label = "米国債売り優勢 (利回り上昇圧力 → ドル買い支援)"
    else:
        bond_flow_label = "米国債需給は均衡圏 (方向感模索)"

    # Correlation & Divergence Analysis between US10Y Yield and USD/JPY
    corr_20d = 0.0
    corr_60d = 0.0
    divergence_signal = "NEUTRAL"
    divergence_label = "金利・為替は連動均衡"
    divergence_score = 0.0

    usdjpy_s = macro_df['USDJPY'].dropna() if 'USDJPY' in macro_df.columns else pd.Series(dtype=float)
    dxy_s = macro_df['DXY'].dropna() if 'DXY' in macro_df.columns else pd.Series(dtype=float)

    dxy_curr = float(dxy_s.iloc[-1]) if not dxy_s.empty else 0.0
    dxy_1w_pct = round(_safe_pct_change(dxy_s, 5), 2)
    dxy_1m_pct = round(_safe_pct_change(dxy_s, 20), 2)

    if not usdjpy_s.empty and not y10y.empty:
        aligned = pd.concat([usdjpy_s.rename('FX'), y10y.rename('US10Y')], axis=1).dropna()
        if len(aligned) >= 25:
            corr_20d = float(aligned['FX'].tail(20).corr(aligned['US10Y'].tail(20)))
            if pd.isna(corr_20d):
                corr_20d = 0.0
        if len(aligned) >= 60:
            corr_60d = float(aligned['FX'].tail(60).corr(aligned['US10Y'].tail(60)))
            if pd.isna(corr_60d):
                corr_60d = 0.0

        # Check 5-day divergence between US10Y and USDJPY when correlation is meaningful
        if len(aligned) >= 20:
            fx_5d_pct = _safe_pct_change(aligned['FX'], 5)
            y10_5d_bp = _safe_series_change(aligned['US10Y'], 5) * 100  # in bps
            # Rough historical beta: 10bp move in US10Y ~ 0.40% move in USDJPY in high-corr regimes
            expected_fx_move_pct = (y10_5d_bp / 10.0) * 0.40
            gap_pct = expected_fx_move_pct - fx_5d_pct

            if corr_20d > 0.35:
                if gap_pct > 0.45:
                    divergence_signal = "CATCHUP_UP"
                    if y10_5d_bp > 0:
                        divergence_label = f"乖離検知: 米10年債利回り上昇({y10_5d_bp:+.1f}bp)に対しUSD/JPYが出遅れ (キャッチアップ上昇余地)"
                    else:
                        divergence_label = f"乖離検知: 米10年債利回り({y10_5d_bp:+.1f}bp)に比べUSD/JPYが過度な下落 (自律反発余地)"
                    divergence_score = min(0.25, gap_pct * 0.25)
                elif gap_pct < -0.45:
                    divergence_signal = "CATCHUP_DOWN"
                    if y10_5d_bp < 0:
                        divergence_label = f"乖離検知: 米10年債利回り低下({y10_5d_bp:+.1f}bp)に対しUSD/JPYが高止まり (調整下落リスク)"
                    else:
                        divergence_label = f"乖離検知: 米10年債利回り上昇({y10_5d_bp:+.1f}bp)以上にUSD/JPYが先行上昇({fx_5d_pct:+.2f}%) (過熱感・一旦の押し目警戒)"
                    divergence_score = max(-0.25, gap_pct * 0.20)
                else:
                    divergence_signal = "ALIGNED"
                    divergence_label = f"高連動状態 (20日相関 {corr_20d:+.2f}): 米長期金利とUSD/JPYは整合的に推移"

    # Compute Composite Treasury USD Bias Score (-1.0 to +1.0, + = USD Bullish / JPY Bearish)
    score = 0.0

    # 1. 10Y Yield level vs 20D/50D SMA & 1W/1M momentum
    if curr_10y > y10_sma20:
        score += 0.18
    else:
        score -= 0.18

    if curr_10y > y10_sma50:
        score += 0.12
    else:
        score -= 0.12

    # 1W change in 10Y (scaled: +/- 15bp -> +/- 0.25)
    score += max(-0.25, min(0.25, chg_10y_1w_bp / 60.0))

    # 2. Short-term yield (3M) & 2Y Futures (ZT=F) monetary policy sensitivity
    score += max(-0.20, min(0.20, chg_3m_1w_bp / 40.0))
    # Futures price UP means yield DOWN -> bearish USD
    score += max(-0.15, min(0.15, -zt_1d_pct * 0.5 - zn_1d_pct * 0.25))

    # 3. Bond ETF flow (TLT UP = yield DOWN = bearish USD)
    score += max(-0.15, min(0.15, -tlt_1w_pct * 0.08))

    # 4. Yield-FX Divergence catchup factor
    score += divergence_score

    us_bias_score = max(-1.0, min(1.0, round(score, 3)))

    # Yield Curve Snapshots for Yield Curve Shape Comparison Chart
    def _curve_snapshot(offset_days: int) -> dict:
        snap = {}
        for tenor, ser in [('3M', y3m), ('5Y', y5y), ('10Y', y10y), ('30Y', y30y)]:
            if ser.empty:
                snap[tenor] = None
            else:
                idx = max(0, len(ser) - 1 - offset_days)
                snap[tenor] = round(float(ser.iloc[idx]), 3)
        return snap

    curve_snapshots = {
        '現在': _curve_snapshot(0),
        '1週間前': _curve_snapshot(5),
        '1ヶ月前': _curve_snapshot(20),
        '3ヶ月前': _curve_snapshot(60),
    }

    # Historical Trajectory Summary Text (Storytelling for AI & UI)
    trend_word_6m = "上昇基調" if chg_10y_6m_bp > 10 else ("低下基調" if chg_10y_6m_bp < -10 else "横ばい圏")
    trend_word_1m = "上昇" if chg_10y_1m_bp > 5 else ("低下" if chg_10y_1m_bp < -5 else "小動き")
    pos_word = "高水準圏" if y10_pct_rank >= 70 else ("低水準圏" if y10_pct_rank <= 30 else "中位レンジ")

    narrative = (
        f"米10年債利回り(長期金利)は現在 **{curr_10y:.3f}%** で、過去6ヶ月レンジ({y10_min:.2f}%〜{y10_max:.2f}%)の "
        f"**上位{y10_pct_rank:.0f}%({pos_word})** に位置しています。"
        f"6ヶ月前比では **{chg_10y_6m_bp:+.1f}bp ({trend_word_6m})**、直近1ヶ月では **{chg_10y_1m_bp:+.1f}bp ({trend_word_1m})**、"
        f"1週間では **{chg_10y_1w_bp:+.1f}bp** の推移です。"
        f"一方、短期金利(3M T-Bill)は **{curr_3m:.3f}%**（1ヶ月比 {chg_3m_1m_bp:+.1f}bp）であり、"
        f"長短金利差(10Y-3M)は **{spread_10_3m:+.3f}% ({curve_shape})** で **{curve_regime_label}** を形成しています。"
    )

    return {
        'status': 'success',
        'fetch_time_jst': datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y-%m-%d %H:%M:%S JST'),
        'last_date': y10y.index[-1].strftime('%Y-%m-%d'),
        'rates_df': rates_df,
        'bonds_df': bonds_df,
        'macro_df': macro_df,
        'yields': {
            '3M': round(curr_3m, 3),
            '5Y': round(curr_5y, 3),
            '10Y': round(curr_10y, 3),
            '30Y': round(curr_30y, 3),
        },
        'changes_bp': {
            '10Y_1d': chg_10y_1d_bp,
            '10Y_1w': chg_10y_1w_bp,
            '10Y_1m': chg_10y_1m_bp,
            '10Y_3m': chg_10y_3m_bp,
            '10Y_6m': chg_10y_6m_bp,
            '3M_1d': chg_3m_1d_bp,
            '3M_1w': chg_3m_1w_bp,
            '3M_1m': chg_3m_1m_bp,
            '3M_3m': chg_3m_3m_bp,
            '3M_6m': chg_3m_6m_bp,
            '5Y_1w': chg_5y_1w_bp,
            '5Y_1m': chg_5y_1m_bp,
            '30Y_1w': chg_30y_1w_bp,
            '30Y_1m': chg_30y_1m_bp,
        },
        'positioning': {
            '10Y_min_6m': round(y10_min, 3),
            '10Y_max_6m': round(y10_max, 3),
            '10Y_pct_rank': round(y10_pct_rank, 1),
            '10Y_sma20': round(y10_sma20, 3),
            '10Y_sma50': round(y10_sma50, 3),
            '3M_pct_rank': round(y3m_pct_rank, 1),
        },
        'curve': {
            'spread_10y_3m': round(spread_10_3m, 3),
            'spread_10y_5y': round(spread_10_5y, 3),
            'spread_10y_3m_1w_chg_bp': spread_10_3m_1w_chg_bp,
            'spread_10y_3m_1m_chg_bp': spread_10_3m_1m_chg_bp,
            'shape': curve_shape,
            'regime': curve_regime,
            'regime_label': curve_regime_label,
            'regime_desc': curve_regime_desc,
            'snapshots': curve_snapshots,
        },
        'bonds': {
            'TLT_price': round(tlt_curr, 2),
            'TLT_1w_pct': tlt_1w_pct,
            'TLT_1m_pct': tlt_1m_pct,
            'TLT_3m_pct': tlt_3m_pct,
            'IEF_price': round(ief_curr, 2),
            'IEF_1w_pct': ief_1w_pct,
            'IEF_1m_pct': ief_1m_pct,
            'SHY_price': round(shy_curr, 2),
            'SHY_1w_pct': shy_1w_pct,
            'SHY_1m_pct': shy_1m_pct,
            'ZN_1d_pct': zn_1d_pct,
            'ZN_1w_pct': zn_1w_pct,
            'ZT_1d_pct': zt_1d_pct,
            'ZT_1w_pct': zt_1w_pct,
            'flow_label': bond_flow_label,
        },
        'fx_linkage': {
            'corr_20d': round(corr_20d, 2),
            'corr_60d': round(corr_60d, 2),
            'divergence_signal': divergence_signal,
            'divergence_label': divergence_label,
            'divergence_score': round(divergence_score, 3),
            'dxy_price': round(dxy_curr, 2),
            'dxy_1w_pct': dxy_1w_pct,
            'dxy_1m_pct': dxy_1m_pct,
        },
        'us_bias_score': us_bias_score,
        'narrative': narrative,
    }


def _build_fallback_treasury(reason: str) -> dict:
    """Safe fallback dictionary if remote Treasury data fetch fails."""
    return {
        'status': 'fallback',
        'error': reason,
        'fetch_time_jst': datetime.now(ZoneInfo('Asia/Tokyo')).strftime('%Y-%m-%d %H:%M:%S JST'),
        'last_date': 'N/A',
        'rates_df': pd.DataFrame(),
        'bonds_df': pd.DataFrame(),
        'macro_df': pd.DataFrame(),
        'yields': {'3M': 4.20, '5Y': 4.60, '10Y': 4.80, '30Y': 5.10},
        'changes_bp': {
            '10Y_1d': 0.0, '10Y_1w': 0.0, '10Y_1m': 0.0, '10Y_3m': 0.0, '10Y_6m': 0.0,
            '3M_1d': 0.0, '3M_1w': 0.0, '3M_1m': 0.0, '3M_3m': 0.0, '3M_6m': 0.0,
            '5Y_1w': 0.0, '5Y_1m': 0.0, '30Y_1w': 0.0, '30Y_1m': 0.0,
        },
        'positioning': {
            '10Y_min_6m': 4.20, '10Y_max_6m': 5.00, '10Y_pct_rank': 50.0,
            '10Y_sma20': 4.80, '10Y_sma50': 4.80, '3M_pct_rank': 50.0,
        },
        'curve': {
            'spread_10y_3m': 0.60, 'spread_10y_5y': 0.20,
            'spread_10y_3m_1w_chg_bp': 0.0, 'spread_10y_3m_1m_chg_bp': 0.0,
            'shape': '順イールド (推定)', 'regime': 'STABLE',
            'regime_label': 'データ取得フォールバック', 'regime_desc': reason,
            'snapshots': {},
        },
        'bonds': {
            'TLT_price': 85.0, 'TLT_1w_pct': 0.0, 'TLT_1m_pct': 0.0, 'TLT_3m_pct': 0.0,
            'IEF_price': 92.0, 'IEF_1w_pct': 0.0, 'IEF_1m_pct': 0.0,
            'SHY_price': 81.5, 'SHY_1w_pct': 0.0, 'SHY_1m_pct': 0.0,
            'ZN_1d_pct': 0.0, 'ZN_1w_pct': 0.0, 'ZT_1d_pct': 0.0, 'ZT_1w_pct': 0.0,
            'flow_label': '取得待ち',
        },
        'fx_linkage': {
            'corr_20d': 0.0, 'corr_60d': 0.0,
            'divergence_signal': 'NEUTRAL', 'divergence_label': 'フォールバックモード',
            'divergence_score': 0.0, 'dxy_price': 104.0, 'dxy_1w_pct': 0.0, 'dxy_1m_pct': 0.0,
        },
        'us_bias_score': 0.0,
        'narrative': f"米国債・金利データのリアルタイム取得が一時的に制限されています ({reason})。",
    }
