"""
Chicago IMM Currency Futures (JPY) Positioning & Historical FX Intervention Risk AI Analyzer.

Data sources:
- Primary (Live): Official CFTC Public Reporting Environment (Socrata API)
  Legacy Futures Only COT Report, Contract Code '097741' (CME Japanese Yen Futures).
  This is the exact same official weekly dataset displayed on Gaitame.com (外為どっとコム)
  at https://www.gaitame.com/markets/imm.html.
- Supplemental: Gaitame.com IMM report headlines via RSS (Google News scoped to gaitame.com).
- Historical FX Interventions: Japan Ministry of Finance (財務省) 外国為替平衡操作実績 (2022-2026).
- Daily USD/JPY reference history: yfinance ('USDJPY=X').
"""
from __future__ import annotations

from datetime import datetime, date
from zoneinfo import ZoneInfo
import json
import os
import re
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd


# Official Gaitame.com URLs
GAITAME_IMM_URL = "https://www.gaitame.com/markets/imm.html"
GAITAME_MEDIA_URL = (
    "https://www.gaitame.com/media/tag/"
    "%E4%BB%8A%E9%80%B1%E3%81%AEIMM%E3%83%9D%E3%82%B8%E3%82%B7%E3%83%A7%E3%83%B3/"
)
CFTC_COT_API_BASE = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
CFTC_JPY_CONTRACT_CODE = "097741"  # CME Japanese Yen Futures (12,500,000 JPY / contract)


# Verified Japan Ministry of Finance (財務省) FX Intervention Events (Yen-buying / USD-selling)
HISTORICAL_INTERVENTIONS = [
    {
        "id": "2022_09",
        "date": "2022-09-22",
        "label": "2022年9月 単独介入",
        "period_label": "2022/09/22",
        "amount_trillion_jpy": 2.84,
        "type": "単独介入",
        "usdjpy_level": 145.90,
        "fallback_imm_net": -75800,
        "fallback_imm_long": 31400,
        "fallback_imm_short": 107200,
        "note": "約24年ぶりの円買い介入。145円台から一時140円台へ急落。",
    },
    {
        "id": "2022_10",
        "date": "2022-10-21",
        "label": "2022年10月 単独介入",
        "period_label": "2022/10/21・24",
        "amount_trillion_jpy": 6.35,
        "type": "単独介入 (2日計)",
        "usdjpy_level": 151.94,
        "fallback_imm_net": -74400,
        "fallback_imm_long": 31000,
        "fallback_imm_short": 105400,
        "note": "151円台突破を受け覆面介入(10/21: 5.62兆円, 10/24: 0.73兆円)。",
    },
    {
        "id": "2024_04",
        "date": "2024-04-29",
        "label": "2024年4-5月 単独介入",
        "period_label": "2024/04/29・05/01",
        "amount_trillion_jpy": 9.79,
        "type": "単独介入 (2日計)",
        "usdjpy_level": 160.17,
        "fallback_imm_net": -179919,
        "fallback_imm_long": 24800,
        "fallback_imm_short": 204719,
        "note": "160円台突破・薄商い祝日介入(4/29: 5.92兆円, 5/1: 3.87兆円)。",
    },
    {
        "id": "2024_07",
        "date": "2024-07-11",
        "label": "2024年7月 単独介入",
        "period_label": "2024/07/11・12",
        "amount_trillion_jpy": 5.53,
        "type": "単独介入 (2日計)",
        "usdjpy_level": 161.70,
        "fallback_imm_net": -184400,
        "fallback_imm_long": 29300,
        "fallback_imm_short": 213700,
        "note": "米CPI発表直後に実施(7/11: 3.17兆円, 7/12: 2.37兆円)。歴史的円売り越し直後。",
    },
    {
        "id": "2026_04",
        "date": "2026-04-30",
        "label": "2026年4-5月 単独介入",
        "period_label": "2026/04/30・05/04・06",
        "amount_trillion_jpy": 11.73,
        "type": "単独介入 (3日計)",
        "usdjpy_level": 160.80,
        "fallback_imm_net": -83208,
        "fallback_imm_long": 42000,
        "fallback_imm_short": 125208,
        "note": "再び160円台後半到達で実施(4/30: 6.28兆円, 5/4: 0.78兆円, 5/6: 4.68兆円)。",
    },
    {
        "id": "2026_07",
        "date": "2026-07-30",
        "label": "2026年7-8月 日米協調含む介入",
        "period_label": "2026/07/30・31・08/03",
        "amount_trillion_jpy": 15.40,
        "type": "日米協調含む (3日計)",
        "usdjpy_level": 163.20,
        "fallback_imm_net": -101990,
        "fallback_imm_long": 38500,
        "fallback_imm_short": 140490,
        "note": "過去最大級(7/30: 7.98兆円, 7/31: 5.55兆円[日米協調], 8/3: 1.87兆円)。",
    },
]


# Offline fallback IMM benchmark series (used only if live CFTC API is unreachable)
FALLBACK_IMM_RECORDS = [
    ("2022-09-06", 31400, 107200, 215000),
    ("2022-09-20", 33000, 104000, 212000),
    ("2022-09-27", 33100, 104900, 210000),
    ("2022-10-04", 31000, 105400, 214000),
    ("2022-10-18", 30800, 108500, 218000),
    ("2022-10-25", 33500, 109200, 221000),
    ("2023-06-27", 29000, 141000, 250000),
    ("2024-04-02", 34500, 143200, 285000),
    ("2024-04-23", 24800, 204719, 328000),
    ("2024-04-30", 32100, 151600, 290000),
    ("2024-07-02", 29300, 213700, 342000),
    ("2024-07-30", 39800, 146800, 295000),
    ("2026-04-14", 42000, 125208, 280000),
    ("2026-07-28", 38500, 140490, 292000),
    ("2026-12-01", 155615, 65000, 285000),
    ("2026-12-08", 120557, 80000, 278000),
    ("2026-12-16", 94824, 90000, 272000),
]


INTERVENTION_NEWS_KEYWORDS_HIGH = [
    "レートチェック", "rate check", "協調介入", "coordinated intervention",
    "実弾介入", "円買い介入", "覆面介入", "断固たる措置", "decisive action",
    "過度な変動", "投機的な動き", "あらゆる手段", "排除しない", "all options"
]
INTERVENTION_NEWS_KEYWORDS_MED = [
    "為替介入", "口先介入", "財務省", "財務相", "財務官", "牽制",
    "intervention", "verbal", "mof", "ministry of finance", "excessive volatility",
    "急激な円安", "円安警戒", "警戒感", "介入警戒"
]


def _enrich_imm_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Computes net position, OI ratio, WoW/4W changes, z-score, and percentile."""
    if df.empty:
        return df

    df = df.copy().sort_values("date").reset_index(drop=True)
    df["net"] = df["long"] - df["short"]
    df["net_pct_oi"] = np.where(
        df["open_interest"] > 0,
        (df["net"] / df["open_interest"]) * 100.0,
        0.0,
    )
    df["wow_change"] = df["net"].diff(1).fillna(0.0)
    df["change_4w"] = df["net"].diff(4).fillna(df["net"].diff(min(len(df) - 1, 1))).fillna(0.0)

    # 3-year rolling window (~156 weeks) if enough rows, else expanding
    win = min(156, max(12, len(df)))
    roll_mean = df["net"].rolling(win, min_periods=4).mean()
    roll_std = df["net"].rolling(win, min_periods=4).std().replace(0, np.nan)
    df["z_score"] = ((df["net"] - roll_mean) / roll_std).fillna(0.0)

    return df


def _fetch_cftc_imm_jpy(limit: int = 265) -> tuple[pd.DataFrame, str, str]:
    """
    Fetches official weekly CFTC COT Legacy Futures Only data for CME JPY (097741).
    Returns: (df, source_status, source_label)
    """
    params = {
        "$where": f"cftc_contract_market_code='{CFTC_JPY_CONTRACT_CODE}'",
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": str(limit),
        "$select": (
            "report_date_as_yyyy_mm_dd,"
            "noncomm_positions_long_all,"
            "noncomm_positions_short_all,"
            "noncomm_postions_spread_all,"
            "open_interest_all"
        ),
    }
    url = f"{CFTC_COT_API_BASE}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ForexAI-Vision/1.0 (+https://www.gaitame.com/markets/imm.html)",
            "Accept": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw_text = resp.read().decode("utf-8")
            rows = json.loads(raw_text)

        if not isinstance(rows, list) or len(rows) < 5:
            raise ValueError("CFTC API returned insufficient rows")

        parsed = []
        for r in rows:
            dt_str = str(r.get("report_date_as_yyyy_mm_dd", ""))[:10]
            if not dt_str:
                continue
            parsed.append(
                {
                    "date": pd.to_datetime(dt_str),
                    "long": float(r.get("noncomm_positions_long_all", 0) or 0),
                    "short": float(r.get("noncomm_positions_short_all", 0) or 0),
                    "spread": float(r.get("noncomm_postions_spread_all", 0) or 0),
                    "open_interest": float(r.get("open_interest_all", 0) or 0),
                }
            )

        if not parsed:
            raise ValueError("No valid CFTC rows parsed")

        df = _enrich_imm_dataframe(pd.DataFrame(parsed))
        return (
            df,
            "live",
            "CFTC公式API (外為どっとコム IMM通貨先物データと同一ソース)",
        )
    except Exception:
        fallback_rows = [
            {
                "date": pd.to_datetime(d),
                "long": float(lng),
                "short": float(sht),
                "spread": 0.0,
                "open_interest": float(oi),
            }
            for d, lng, sht, oi in FALLBACK_IMM_RECORDS
        ]
        df = _enrich_imm_dataframe(pd.DataFrame(fallback_rows))
        return (
            df,
            "fallback",
            "フォールバック参照値 (CFTC/外為どっとコム公表履歴ベース)",
        )


def _fetch_gaitame_imm_articles(limit: int = 4) -> list[dict]:
    """Fetches recent Gaitame.com IMM position article links via RSS."""
    articles: list[dict] = []
    try:
        import feedparser

        rss_url = (
            "https://news.google.com/rss/search?"
            "q=site:gaitame.com+IMM+%E3%83%9D%E3%82%B8%E3%82%B7%E3%83%A7%E3%83%B3"
            "&hl=ja&gl=JP&ceid=JP:ja"
        )
        feed = feedparser.parse(rss_url)
        for entry in feed.entries[:limit]:
            title = entry.get("title", "").strip()
            if not title:
                continue
            if " - " in title:
                title = title.rsplit(" - ", 1)[0]
            articles.append(
                {
                    "title": title,
                    "link": entry.get("link", GAITAME_MEDIA_URL),
                    "published": entry.get("published", ""),
                }
            )
    except Exception:
        pass
    return articles


def _fetch_usdjpy_daily_history(start_date: str = "2022-01-01") -> pd.DataFrame:
    """Fetches daily USD/JPY OHLC close series from yfinance for historical chart overlay."""
    try:
        import yfinance as yf

        raw = yf.download(
            "USDJPY=X",
            start=start_date,
            interval="1d",
            progress=False,
            auto_adjust=False,
        )
        if raw is None or raw.empty:
            return pd.DataFrame()

        if isinstance(raw.columns, pd.MultiIndex):
            close_s = raw["Close"]
            if isinstance(close_s, pd.DataFrame):
                close_s = close_s.iloc[:, 0]
        else:
            close_s = raw["Close"]

        out = pd.DataFrame({"close": close_s}).dropna()
        if out.index.tz is not None:
            out.index = out.index.tz_localize(None)
        out = out.sort_index()
        return out
    except Exception:
        return pd.DataFrame()


def _match_interventions_with_imm(imm_df: pd.DataFrame, source_status: str) -> list[dict]:
    """Pairs each historical MoF FX intervention with the nearest prior IMM report."""
    matched: list[dict] = []
    for ev in HISTORICAL_INTERVENTIONS:
        ev_copy = dict(ev)
        ev_dt = pd.to_datetime(ev["date"])

        imm_matched = False
        if not imm_df.empty and source_status == "live":
            prior = imm_df[imm_df["date"] <= ev_dt]
            after_4w = imm_df[imm_df["date"] > ev_dt].head(4)
            if not prior.empty:
                row = prior.iloc[-1]
                # Ensure the matched report is within 14 days of the event
                if (ev_dt - row["date"]).days <= 14:
                    ev_copy["imm_report_date"] = row["date"].strftime("%Y-%m-%d")
                    ev_copy["imm_net_before"] = int(round(row["net"]))
                    ev_copy["imm_long_before"] = int(round(row["long"]))
                    ev_copy["imm_short_before"] = int(round(row["short"]))
                    ev_copy["imm_wow_before"] = int(round(row["wow_change"]))
                    ev_copy["imm_4w_before"] = int(round(row["change_4w"]))
                    ev_copy["imm_pct_oi"] = round(float(row["net_pct_oi"]), 1)
                    ev_copy["imm_net_after_4w"] = (
                        int(round(after_4w.iloc[-1]["net"])) if not after_4w.empty else None
                    )
                    ev_copy["imm_data_verified"] = True
                    imm_matched = True

        if not imm_matched:
            ev_copy["imm_report_date"] = f"{ev['date']}以前(参照)"
            ev_copy["imm_net_before"] = int(ev["fallback_imm_net"])
            ev_copy["imm_long_before"] = int(ev["fallback_imm_long"])
            ev_copy["imm_short_before"] = int(ev["fallback_imm_short"])
            ev_copy["imm_wow_before"] = 0
            ev_copy["imm_4w_before"] = 0
            ev_copy["imm_pct_oi"] = 0.0
            ev_copy["imm_net_after_4w"] = None
            ev_copy["imm_data_verified"] = False

        matched.append(ev_copy)
    return matched


def fetch_imm_intervention_bundle() -> dict:
    """
    Fetches all data needed for IMM positioning & historical intervention analysis.
    Safe to cache via Streamlit @st.cache_data(ttl=1800).
    """
    imm_df, source_status, source_label = _fetch_cftc_imm_jpy(limit=265)
    usdjpy_daily = _fetch_usdjpy_daily_history(start_date="2022-01-01")
    gaitame_articles = _fetch_gaitame_imm_articles(limit=4)
    interventions = _match_interventions_with_imm(imm_df, source_status)

    latest = imm_df.iloc[-1] if not imm_df.empty else None
    net_series = imm_df["net"] if not imm_df.empty else pd.Series(dtype=float)

    latest_net = int(round(latest["net"])) if latest is not None else 0
    latest_long = int(round(latest["long"])) if latest is not None else 0
    latest_short = int(round(latest["short"])) if latest is not None else 0
    latest_oi = int(round(latest["open_interest"])) if latest is not None else 0
    latest_wow = int(round(latest["wow_change"])) if latest is not None else 0
    latest_4w = int(round(latest["change_4w"])) if latest is not None else 0
    latest_pct_oi = round(float(latest["net_pct_oi"]), 1) if latest is not None else 0.0
    latest_z = round(float(latest["z_score"]), 2) if latest is not None else 0.0
    latest_date_str = latest["date"].strftime("%Y-%m-%d") if latest is not None else "N/A"

    # Percentile rank over entire fetched history (0% = most extreme net short, 100% = most extreme net long)
    if not net_series.empty:
        percentile_rank = round(float((net_series <= latest_net).mean() * 100.0), 1)
        hist_min = int(round(net_series.min()))
        hist_max = int(round(net_series.max()))
    else:
        percentile_rank = 50.0
        hist_min = -185000
        hist_max = 120000

    # Summary statistics across past interventions
    over_160_events = [e for e in interventions if e["usdjpy_level"] >= 160.0]
    all_nets = [e["imm_net_before"] for e in interventions]
    over_160_nets = [e["imm_net_before"] for e in over_160_events]

    stats = {
        "all_count": len(interventions),
        "over_160_count": len(over_160_events),
        "avg_imm_all": int(round(np.mean(all_nets))) if all_nets else -100000,
        "avg_imm_over_160": int(round(np.mean(over_160_nets))) if over_160_nets else -135000,
        "min_imm_over_160": int(round(np.min(over_160_nets))) if over_160_nets else -184400,
        "max_imm_over_160": int(round(np.max(over_160_nets))) if over_160_nets else -83208,
        "avg_level_over_160": round(float(np.mean([e["usdjpy_level"] for e in over_160_events])), 2) if over_160_events else 161.5,
        "total_2026_trillion": round(
            sum(e["amount_trillion_jpy"] for e in interventions if e["date"].startswith("2026")),
            2,
        ),
        "last_intervention_date": interventions[-1]["date"] if interventions else "2026-07-30",
        "last_intervention_label": interventions[-1]["label"] if interventions else "N/A",
        "last_intervention_level": interventions[-1]["usdjpy_level"] if interventions else 163.2,
    }

    return {
        "source_status": source_status,
        "source_label": source_label,
        "gaitame_url": GAITAME_IMM_URL,
        "gaitame_media_url": GAITAME_MEDIA_URL,
        "fetched_at_jst": datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d %H:%M JST"),
        "imm_df": imm_df,
        "usdjpy_daily": usdjpy_daily,
        "gaitame_articles": gaitame_articles,
        "interventions": interventions,
        "stats": stats,
        "latest": {
            "date": latest_date_str,
            "net": latest_net,
            "long": latest_long,
            "short": latest_short,
            "open_interest": latest_oi,
            "wow_change": latest_wow,
            "change_4w": latest_4w,
            "net_pct_oi": latest_pct_oi,
            "z_score": latest_z,
            "percentile_rank": percentile_rank,
            "hist_min": hist_min,
            "hist_max": hist_max,
            "side_label": "円買い越し (ネットロング)" if latest_net > 0 else ("円売り越し (ネットショート)" if latest_net < 0 else "ほぼ均衡"),
        },
    }


def _scan_intervention_news(news_items: list[dict] | None) -> tuple[float, list[str]]:
    """Scans FX headlines for official intervention / rate-check / MoF rhetoric."""
    if not news_items:
        return 0.0, []

    hits_high = []
    hits_med = []
    for item in news_items:
        title = str(item.get("title", ""))
        low = title.lower()
        if any(kw.lower() in low for kw in INTERVENTION_NEWS_KEYWORDS_HIGH):
            hits_high.append(title)
        elif any(kw.lower() in low for kw in INTERVENTION_NEWS_KEYWORDS_MED):
            hits_med.append(title)

    raw = min(1.0, len(hits_high) * 0.45 + len(hits_med) * 0.22)
    matched = (hits_high + hits_med)[:3]
    return raw, matched


def _compute_usdjpy_speed_metrics(usdjpy_daily: pd.DataFrame, usd_jpy_rate: float) -> dict:
    """Computes 5-day / 20-day USD/JPY rise and realized volatility."""
    if usdjpy_daily is None or usdjpy_daily.empty:
        return {"chg_5d": 0.0, "chg_20d": 0.0, "vol_20d_pct": 10.0}

    s = usdjpy_daily["close"].dropna()
    chg_5d = float(usd_jpy_rate - s.iloc[-6]) if len(s) >= 6 else 0.0
    chg_20d = float(usd_jpy_rate - s.iloc[-21]) if len(s) >= 21 else 0.0
    rets = s.pct_change().dropna().tail(20)
    vol_20d_pct = float(rets.std() * np.sqrt(252) * 100.0) if len(rets) >= 5 else 10.0
    return {
        "chg_5d": round(chg_5d, 2),
        "chg_20d": round(chg_20d, 2),
        "vol_20d_pct": round(vol_20d_pct, 1),
    }


def _score_intervention_factors(
    usd_jpy_rate: float,
    bundle: dict,
    news_items: list[dict] | None,
    treasury: dict | None,
    now_dt: datetime,
) -> dict:
    """
    Quantitative 5-dimension intervention probability model (0 - 100 scale).
    Returns factor scores, raw sub-metrics, total probability, and risk tier.
    """
    latest = bundle["latest"]
    stats = bundle["stats"]
    net = latest["net"]
    wow = latest["wow_change"]
    chg_4w = latest["change_4w"]
    pct_rank = latest["percentile_rank"]
    speed = _compute_usdjpy_speed_metrics(bundle.get("usdjpy_daily"), usd_jpy_rate)
    news_intensity, news_hits = _scan_intervention_news(news_items)

    # 1. 為替水準・節目過熱度 (max 30 pt)
    if usd_jpy_rate < 155.0:
        level_score = max(1.0, (usd_jpy_rate - 145.0) * 0.4)
    elif usd_jpy_rate < 160.0:
        # 155 -> 5pt, 159.99 -> 16pt
        level_score = 5.0 + ((usd_jpy_rate - 155.0) / 5.0) * 11.0
    elif usd_jpy_rate < 161.0:
        level_score = 18.0 + (usd_jpy_rate - 160.0) * 3.5
    elif usd_jpy_rate < 162.5:
        level_score = 21.5 + ((usd_jpy_rate - 161.0) / 1.5) * 4.5
    elif usd_jpy_rate < 164.0:
        level_score = 26.0 + ((usd_jpy_rate - 162.5) / 1.5) * 3.0
    else:
        level_score = 30.0
    level_score = min(30.0, max(0.0, level_score))

    # 2. IMM投機筋ポジション偏り & 過去介入時比較 (max 25 pt)
    # Note: Extreme net-short (-80k to -185k) drives classic intervention squeeze risk.
    # Small net-long/near-zero after massive unwinding carries moderate transitional risk,
    # whereas deep net-long (+60k+) reduces immediate speculator-crowding risk.
    if net <= -160000:
        position_score = 24.5
    elif net <= -120000:
        position_score = 20.5 + ((-120000 - net) / 40000.0) * 4.0
    elif net <= -80000:
        position_score = 16.0 + ((-80000 - net) / 40000.0) * 4.5
    elif net <= -40000:
        position_score = 11.0 + ((-40000 - net) / 40000.0) * 5.0
    elif net <= 0:
        position_score = 7.0 + (-net / 40000.0) * 4.0
    elif net <= 20000:
        # Near square / very light yen net-long -> vulnerable to flipping net short quickly
        position_score = 4.5 + ((20000 - net) / 20000.0) * 2.5
    elif net <= 60000:
        position_score = 2.0 + ((60000 - net) / 40000.0) * 2.5
    else:
        position_score = 1.5

    # Compare vs average IMM position at historical >=160 JPY/USD interventions
    avg_160_net = stats["avg_imm_over_160"]
    gap_vs_160_avg = net - avg_160_net  # positive means less yen-short than historical avg

    # 3. 急変スピード・ポジション変化速度 (max 20 pt)
    # MoF officially emphasizes speed/disorderly moves; falling IMM net (yen selling) matters even from net-long!
    imm_sell_pace_score = 0.0
    if chg_4w <= -80000:
        imm_sell_pace_score += 8.0
    elif chg_4w <= -40000:
        imm_sell_pace_score += 5.5
    elif chg_4w <= -15000:
        imm_sell_pace_score += 3.0

    if wow <= -35000:
        imm_sell_pace_score += 4.5
    elif wow <= -15000:
        imm_sell_pace_score += 2.5
    elif wow < 0:
        imm_sell_pace_score += 1.0
    imm_sell_pace_score = min(11.0, imm_sell_pace_score)

    fx_speed_score = 0.0
    if speed["chg_5d"] >= 3.0:
        fx_speed_score += 5.5
    elif speed["chg_5d"] >= 1.5:
        fx_speed_score += 3.5
    elif speed["chg_5d"] >= 0.7:
        fx_speed_score += 1.8

    if speed["chg_20d"] >= 6.0:
        fx_speed_score += 3.5
    elif speed["chg_20d"] >= 3.0:
        fx_speed_score += 2.0
    elif speed["chg_20d"] >= 1.0:
        fx_speed_score += 1.0
    fx_speed_score = min(9.0, fx_speed_score)

    velocity_score = min(20.0, imm_sell_pace_score + fx_speed_score)

    # 4. ボラティリティ・流動性・カレンダー要因 (max 10 pt)
    vol_timing_score = 0.0
    if speed["vol_20d_pct"] >= 14.0:
        vol_timing_score += 5.0
    elif speed["vol_20d_pct"] >= 11.0:
        vol_timing_score += 3.5
    elif speed["vol_20d_pct"] >= 8.5:
        vol_timing_score += 2.0
    else:
        vol_timing_score += 1.0

    # Thin liquidity / holiday / year-end / London-NY peak hours
    is_thin_season = (now_dt.month == 12 and now_dt.day >= 20) or (now_dt.month == 1 and now_dt.day <= 4)
    is_golden_week = (now_dt.month == 4 and now_dt.day >= 28) or (now_dt.month == 5 and now_dt.day <= 6)
    is_summer_thin = now_dt.month == 8 and 10 <= now_dt.day <= 18
    if is_thin_season or is_golden_week or is_summer_thin:
        vol_timing_score += 3.5  # Historical preference for thin-liquidity maximum impact
    elif now_dt.weekday() == 4 or (21 <= now_dt.hour or now_dt.hour < 2):
        vol_timing_score += 2.2
    else:
        vol_timing_score += 1.2
    vol_timing_score = min(10.0, vol_timing_score)

    # 5. 当局警戒・ニュース・米金利乖離環境 (max 15 pt)
    news_score_part = news_intensity * 8.0

    # Time since last major intervention (cooling-off vs recurring risk)
    try:
        last_dt = datetime.strptime(stats["last_intervention_date"], "%Y-%m-%d").date()
        days_since_last = max(0, (now_dt.date() - last_dt).days)
    except Exception:
        days_since_last = 120

    # Past cycle shows authorities tolerate waiting 2-4 months before stepping back in at >=160
    cycle_score = 3.5 if days_since_last >= 60 else (2.0 if days_since_last >= 21 else 1.5)

    # US 10Y yield dynamics (if yields falling while USD/JPY >=160, yen weakness looks "speculative" -> higher risk)
    y10_1w = 0.0
    if treasury:
        y10_1w = float(treasury.get("changes_bp", {}).get("10Y_1w", 0.0) or 0.0)
    if usd_jpy_rate >= 160.0 and y10_1w < -3.0:
        yield_div_score = 3.5
    elif usd_jpy_rate >= 160.0 and y10_1w <= 3.0:
        yield_div_score = 2.0
    else:
        yield_div_score = 1.0

    macro_news_score = min(15.0, news_score_part + cycle_score + yield_div_score)

    raw_total = level_score + position_score + velocity_score + vol_timing_score + macro_news_score
    # Gate when well below 160 JPY/USD so probability realistically reflects current threshold
    if usd_jpy_rate < 155.0:
        prob = min(22.0, raw_total * 0.45)
    elif usd_jpy_rate < 160.0:
        prob = min(48.0, raw_total * 0.72)
    else:
        prob = min(96.0, max(12.0, raw_total))

    prob = round(prob, 1)

    if prob >= 70:
        risk_level = "極めて高い (厳戒警報)"
        risk_color = "#ef4444"
    elif prob >= 52:
        risk_level = "高い (警戒水準)"
        risk_color = "#f97316"
    elif prob >= 35:
        risk_level = "中程度 (注意監視)"
        risk_color = "#f59e0b"
    elif prob >= 20:
        risk_level = "やや低い (観察継続)"
        risk_color = "#38bdf8"
    else:
        risk_level = "低い (待機圏)"
        risk_color = "#10b981"

    return {
        "evaluated_rate": round(usd_jpy_rate, 3),
        "probability_pct": prob,
        "risk_level": risk_level,
        "risk_color": risk_color,
        "factors": [
            {"name": "為替水準・節目過熱度", "score": round(level_score, 1), "max": 30},
            {"name": "IMM投機筋ポジション偏り", "score": round(position_score, 1), "max": 25},
            {"name": "円売り速度・レート急変", "score": round(velocity_score, 1), "max": 20},
            {"name": "ボラティリティ・流動性", "score": round(vol_timing_score, 1), "max": 10},
            {"name": "当局牽制・ニュース・金利乖離", "score": round(macro_news_score, 1), "max": 15},
        ],
        "speed": speed,
        "gap_vs_160_avg": int(round(gap_vs_160_avg)),
        "days_since_last_intervention": days_since_last,
        "news_hits": news_hits,
        "y10_1w_bp": round(y10_1w, 1),
        "is_thin_liquidity_window": bool(is_thin_season or is_golden_week or is_summer_thin),
        "imm_sell_pace_score": round(imm_sell_pace_score, 1),
        "fx_speed_score": round(fx_speed_score, 1),
        "percentile_rank": pct_rank,
    }


def evaluate_intervention_probability(
    usd_jpy_rate: float,
    bundle: dict,
    news_items: list[dict] | None = None,
    treasury: dict | None = None,
    now_dt: datetime | None = None,
) -> dict:
    """
    Evaluates live FX intervention probability.
    If USD/JPY >= 160.00, active intervention mode is triggered.
    If USD/JPY < 160.00, also computes a conditional simulation at 160.50 JPY/USD.
    """
    if now_dt is None:
        now_dt = datetime.now(ZoneInfo("Asia/Tokyo"))

    is_over_160 = usd_jpy_rate >= 160.0
    active_eval = _score_intervention_factors(usd_jpy_rate, bundle, news_items, treasury, now_dt)

    sim_160_eval = None
    if not is_over_160:
        sim_160_eval = _score_intervention_factors(160.50, bundle, news_items, treasury, now_dt)

    return {
        "usd_jpy_rate": round(usd_jpy_rate, 3),
        "is_over_160": is_over_160,
        "active": active_eval,
        "sim_160": sim_160_eval,
        "probability_pct": active_eval["probability_pct"],
        "risk_level": active_eval["risk_level"],
        "risk_color": active_eval["risk_color"],
    }


def _extract_ai_probability(text: str) -> float | None:
    """Extracts an AI-calibrated percentage from Gemini output if present."""
    patterns = [
        r"AI総合介入確率\s*[:：]\s*\*{0,2}(\d{1,3}(?:\.\d+)?)\s*%",
        r"AI判定確率\s*[:：]\s*\*{0,2}(\d{1,3}(?:\.\d+)?)\s*%",
        r"最終判定確率\s*[:：]\s*\*{0,2}(\d{1,3}(?:\.\d+)?)\s*%",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            val = float(m.group(1))
            if 0.0 <= val <= 99.0:
                return round(val, 1)
    return None


def generate_intervention_ai_report(
    bundle: dict,
    evaluation: dict,
    treasury: dict | None = None,
    api_key: str | None = None,
) -> dict:
    """
    Produces a detailed AI evaluation comparing current Gaitame.com / Chicago IMM
    JPY positioning with historical FX intervention episodes.

    Returns dict with:
      - engine_label: str ('Gemini 2.5 Flash AI詳細検討' or '内蔵クオンツAI推論エンジン')
      - ai_probability_pct: float (calibrated probability when USD/JPY >= 160 or current)
      - used_gemini: bool
      - report_md: str (rich Markdown analysis)
    """
    latest = bundle["latest"]
    stats = bundle["stats"]
    interventions = bundle["interventions"]
    active = evaluation["active"]
    usd_jpy = evaluation["usd_jpy_rate"]
    is_over_160 = evaluation["is_over_160"]
    base_prob = active["probability_pct"]

    # Build structured historical comparison text for prompts & fallback report
    hist_lines = []
    for ev in interventions:
        after_str = (
            f" → 介入4週後: {ev['imm_net_after_4w']:+,}枚"
            if ev.get("imm_net_after_4w") is not None
            else ""
        )
        hist_lines.append(
            f"- {ev['period_label']} ({ev['type']} / {ev['amount_trillion_jpy']:.2f}兆円 / USD/JPY {ev['usdjpy_level']:.2f}): "
            f"直前IMMネット {ev['imm_net_before']:+,}枚 (買い {ev['imm_long_before']:,} / 売り {ev['imm_short_before']:,}){after_str}｜{ev['note']}"
        )
    hist_block = "\n".join(hist_lines)

    factor_block = "\n".join(
        [f"- {f['name']}: {f['score']:.1f} / {f['max']} pt" for f in active["factors"]]
    )

    news_block = (
        "\n".join([f"- {h}" for h in active["news_hits"]])
        if active["news_hits"]
        else "- 直近ヘッドラインで強い介入関連語句は未検出"
    )

    gemini_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gemini_key:
        try:
            import google.generativeai as genai

            genai.configure(api_key=gemini_key)
            model = genai.GenerativeModel("gemini-2.5-flash")

            mode_desc = (
                f"現在USD/JPYは {usd_jpy:.3f}円 で **160円/USD以上の警戒対象圏** です。"
                if is_over_160
                else f"現在USD/JPYは {usd_jpy:.3f}円（160円未満）。160.50円到達時の条件付きシミュレーション確率は {evaluation['sim_160']['probability_pct']:.1f}% です。"
            )

            prompt = f"""
あなたは元財務省・機関投資家デスク出身のFXチーフ為替ストラテジスト兼クオンツAIです。
外為どっとコム（CFTC公式データ同一ソース）の「シカゴIMM通貨先物・投機筋（非商業部門）円ポジション」を
過去の為替介入時データ（2022年〜2026年）と詳細に比較し、為替が160円/USD以上の局面における為替介入実施可能性(%)を深く検討してください。

【現在の市場状況】
- {mode_desc}
- 現在USD/JPY: {usd_jpy:.3f}円 (過去5営業日変化: {active['speed']['chg_5d']:+.2f}円 / 過去20営業日変化: {active['speed']['chg_20d']:+.2f}円 / 20日年率ボラティリティ: {active['speed']['vol_20d_pct']:.1f}%)
- 米10年債利回り 1週間変化: {active['y10_1w_bp']:+.1f} bp
- 薄商いカレンダー要因(年末年始/GW/お盆): {'該当' if active['is_thin_liquidity_window'] else '通常期'}

【最新 シカゴIMM投機筋 円ポジション (集計日: {latest['date']} / {bundle['source_label']})】
- ネットポジション: {latest['net']:+,}枚（{latest['side_label']}）
- ロング(円買い): {latest['long']:,}枚 / ショート(円売り): {latest['short']:,}枚 / 建玉(OI): {latest['open_interest']:,}枚 (ネット/OI比: {latest['net_pct_oi']:+.1f}%)
- 前週比変化: {latest['wow_change']:+,}枚 / 4週間変化: {latest['change_4w']:+,}枚
- 過去5年レンジ内パーセンタイル: {latest['percentile_rank']:.1f}% (最小 {latest['hist_min']:+,}枚 〜 最大 {latest['hist_max']:+,}枚) / 3年Zスコア: {latest['z_score']:+.2f}

【過去の為替介入実績と直前IMMポジション比較】
{hist_block}
- 160円/USD以上の過去介入({stats['over_160_count']}局面) 平均直前IMMネット: {stats['avg_imm_over_160']:+,}枚
- 現在値と160円以上過去介入平均との差: {active['gap_vs_160_avg']:+,}枚
- 前回介入({stats['last_intervention_label']})からの経過日数: 約 {active['days_since_last_intervention']}日
- 2026年累計介入額: 約 {stats['total_2026_trillion']:.2f}兆円

【ベース統計モデル内訳 (合計ベース確率: {base_prob:.1f}%)】
{factor_block}

【直近の為替介入関連ニュース】
{news_block}

【重要分析ポイント】
1. ネットポジションの「絶対水準（円買い越し vs 円売り越し）」と「変化速度（例：円買い越し急減＝事実上の大規模円売りフロー）」の両面を厳密に評価すること。
2. 160円以上での過去介入（2024年4-5月, 2024年7月, 2026年4-5月, 2026年7-8月）との共通点と相違点を具体的に比較すること。
3. 冒頭の1行目に必ず「AI総合介入確率: XX.X%」の形式で、詳細な検討を経たあなたの最終確率（0〜99%）を明示すること。（※160円未満の場合でも現在の確率を記載し、本文中で160円突破時の上昇確率を解説すること）
4. 出力構成:
   - 1行目: `AI総合介入確率: XX.X%`
   - `#### 🧠 AIエグゼクティブ結論`
   - `#### 📊 過去介入時IMMポジションとの詳細比較`
   - `#### ⚡ ポジション水準と変化速度のクオンツ解釈`
   - `#### 🎯 介入トリガー条件と急落時インパクト試算`
論理的かつ具体的数値を引用した日本語レポートを作成してください。
"""
            response = model.generate_content(prompt)
            if response and response.text:
                text = response.text.strip()
                parsed_prob = _extract_ai_probability(text)
                final_prob = parsed_prob if parsed_prob is not None else base_prob
                return {
                    "engine_label": "Gemini 2.5 Flash AI詳細検討レポート",
                    "ai_probability_pct": final_prob,
                    "base_probability_pct": base_prob,
                    "used_gemini": True,
                    "report_md": text,
                }
        except Exception:
            pass

    # Built-in Deep Quantitative AI Analysis Report (always available, zero API key required)
    net = latest["net"]
    wow = latest["wow_change"]
    chg_4w = latest["change_4w"]
    avg_160 = stats["avg_imm_over_160"]
    gap_160 = active["gap_vs_160_avg"]

    # Positioning interpretation nuance
    if net <= -120000:
        pos_regime = "歴史的な円売り越し極値圏（踏み上げ余地・介入効果ともに最大級）"
        pos_detail = (
            f"現在のIMMネットポジション（**{net:+,}枚**）は、2024年の単独介入直前水準（平均約 **-18万枚**規模）に匹敵する極端な円売り過密状態です。"
            "当局が介入を実施すれば投機筋のロスカット（踏み上げ）を誘発しやすく、**介入の費用対効果が極めて高い環境**と評価されます。"
        )
    elif net <= -60000:
        pos_regime = "明確な円売り越し蓄積圏（2022年・2026年春介入ゾーンに接近）"
        pos_detail = (
            f"現在のネットポジション（**{net:+,}枚**）は、2022年介入時（約-7.5万枚）や2026年4月介入局面（約-8.3万枚）と同等の円売り傾斜です。"
            "160円台での滞在時間や上昇スピードが加速すると、当局の実弾介入トリガーが意識されやすくなります。"
        )
    elif net < 0:
        pos_regime = "軽度〜中程度の円売り越し圏（積み上がり途上）"
        pos_detail = (
            f"現在のネットポジション（**{net:+,}枚**）は円売り越しではあるものの、160円以上の過去介入時平均（**{avg_160:+,}枚**）より約 **{gap_160:+,}枚** 軽い水準です。"
            "投機筋の売り余地がまだ残るため、**『レベル感＋変化速度』が急加速した場合に介入警戒が一段と跳ね上がる**局面です。"
        )
    elif net <= 20000:
        pos_regime = "円買い越し縮小・スクエア近辺（円売り転換の境界領域）"
        pos_detail = (
            f"現在のネットポジション（**{net:+,}枚**）はわずかな円買い越しにとどまり、160円以上の過去介入時平均（**{avg_160:+,}枚**）とは約 **{gap_160:+,}枚** の乖離があります。"
            "歴史的な『極端な円売り過密』とは異なる一方、**ポジションが中立付近まで解消されたことでここからの新規円売り加速や介入への非対称リスクに注意**が必要です。"
        )
    else:
        pos_regime = "明確な円買い越し維持圏（過去介入時とは逆方向の構造）"
        pos_detail = (
            f"現在のネットポジション（**{net:+,}枚**）は円買い越しであり、160円以上の過去介入時平均（**{avg_160:+,}枚**）と逆側の構造です。"
            "ただし、円買い越しが急速に取り崩されている局面では、そのフロー自体がスポットのUSD/JPYを160円超へ押し上げる主因となります。"
        )

    # Velocity interpretation
    if chg_4w <= -60000:
        vel_detail = (
            f"特筆すべきは**変化速度の異常な速さ**です。直近4週間で **{chg_4w:+,}枚**（前週比 **{wow:+,}枚**）もの大規模な円売り方向（買い越し縮小/売り越し拡大）への傾きが生じています。"
            "財務省が介入基準として明言している『過度な・一方向の変動（excessive volatility）』の観点では、ポジションの絶対水準以上に強い警戒シグナルです。"
        )
    elif chg_4w <= -20000:
        vel_detail = (
            f"直近4週間で **{chg_4w:+,}枚**（前週比 **{wow:+,}枚**）の円売り方向への調整が進行しています。"
            "投機筋のモメンタムが円安方向へ傾きつつあり、スポットの上昇加速（過去5日 **{0:+.2f}円**）が伴う場合は警戒度を引き上げるべき局面です。".format(
                active["speed"]["chg_5d"]
            )
        )
    elif chg_4w >= 20000:
        vel_detail = (
            f"直近4週間では **{chg_4w:+,}枚**（前週比 **{wow:+,}枚**）と円買い方向へ戻っており、"
            "投機筋の円売り加速による急激な介入圧力はやや緩和されています。"
        )
    else:
        vel_detail = (
            f"直近4週間の変化幅は **{chg_4w:+,}枚**（前週比 **{wow:+,}枚**）と比較的小幅です。"
            "ポジション変化よりも実際のUSD/JPYの水準と日中の値動きスピード（過去5日 **{0:+.2f}円**）が介入判断を左右しやすい状態です。".format(
                active["speed"]["chg_5d"]
            )
        )

    # Condition headline
    if is_over_160:
        exec_status = (
            f"現在USD/JPYは **{usd_jpy:.3f}円** で **160.00円/USD以上の警戒対象圏** に位置しています。"
            f"内蔵クオンツAIによる総合評価では、直近局面における為替介入可能性は **{base_prob:.1f}%（{active['risk_level']}）** と推計されます。"
        )
    else:
        sim_prob = evaluation["sim_160"]["probability_pct"] if evaluation.get("sim_160") else base_prob
        exec_status = (
            f"現在USD/JPYは **{usd_jpy:.3f}円**（160円/USD未満）のため足元の待機リスクは **{base_prob:.1f}%** ですが、"
            f"**仮に160.50円/USDへ到達した場合のAIシミュレーション確率は {sim_prob:.1f}%** です。"
        )

    thin_note = (
        "加えて現在は**薄商いカレンダー要因（年末年始・GW・夏季休暇帯）に該当**しており、過去（2024年4/29や2026年5/4・7月末）のように少ない金額で最大の急落インパクトを狙う『奇襲介入』リスクが通常期より高まっています。"
        if active["is_thin_liquidity_window"]
        else "通常期の流動性環境であり、東京市場の仲値前後や米重要指標（CPI・雇用統計・FOMC）後の急騰局面が警戒時間帯となります。"
    )

    news_summary_line = (
        f"直近ニュースで介入関連語句（{len(active['news_hits'])}件）を検知しており、当局の口先牽制・市場の警戒感が既に織り込まれ始めています。"
        if active["news_hits"]
        else "直近ニュースでは『レートチェック』『断固たる措置』等の強い緊急シグナルはまだ目立っていませんが、160円超での当局コメントには常時警戒が必要です。"
    )

    # Yield divergence insight
    if usd_jpy >= 160.0 and active["y10_1w_bp"] < -2.0:
        yield_note = (
            f"米10年債利回りが過去1週間で **{active['y10_1w_bp']:+.1f}bp** 低下しているにもかかわらずUSD/JPYが160円超を維持しているため、"
            "『金利差で説明しにくい投機主導の円安』と当局が見なしやすい危険な乖離構造です。"
        )
    else:
        yield_note = (
            f"米10年債利回りの過去1週間変化は **{active['y10_1w_bp']:+.1f}bp**。"
            "米金利の低下にもかかわらず円安が進む局面（金利・為替の逆行）では、介入正当化ロジックが強まります。"
        )

    # Build nearest historical analogies
    sorted_by_closeness = sorted(
        interventions,
        key=lambda e: abs(e["imm_net_before"] - net),
    )
    closest = sorted_by_closeness[0]

    report_lines = [
        f"AI総合介入確率: **{base_prob:.1f}%** （内蔵クオンツAI推論 / サイドバーにGemini APIキーを入力するとLLMによる深掘り再検討も実行可能）",
        "",
        "#### 🧠 AIエグゼクティブ結論",
        f"- {exec_status}",
        f"- **ポジション構造判定**: {pos_regime}",
        f"- 2026年の累計介入実績は約 **{stats['total_2026_trillion']:.2f}兆円**（1991年以降最大級）、前回介入（{stats['last_intervention_label']}）から約 **{active['days_since_last_intervention']}日** が経過しています。",
        "",
        "#### 📊 過去の為替介入時データとの詳細比較",
        f"- 160円/USD以上で実施された過去 **{stats['over_160_count']}局面**（2024年4-5月・7月、2026年4-5月・7-8月）の直前IMM投機筋ネットポジション平均は **{avg_160:+,}枚**（レンジ: {stats['min_imm_over_160']:+,}〜{stats['max_imm_over_160']:+,}枚）。",
        f"- 最新の **{net:+,}枚**（集計日: {latest['date']} / 過去レンジ下位からのパーセンタイル: **{latest['percentile_rank']:.1f}%**）と比較すると、過去160円超介入平均との差は **{gap_160:+,}枚** です。",
        f"- ネット枚数が最も近い過去介入ケースは **{closest['period_label']}**（当時直前 **{closest['imm_net_before']:+,}枚** / {closest['amount_trillion_jpy']:.2f}兆円 / USD/JPY {closest['usdjpy_level']:.2f}円付近）。",
        f"- {pos_detail}",
        "",
        "#### ⚡ ポジション変化速度 & ファンダメンタルズ検討",
        f"- {vel_detail}",
        f"- **流動性・時間帯要因**: {thin_note}",
        f"- **金利乖離 & ニュース監視**: {yield_note} {news_summary_line}",
        "",
        "#### 🎯 今後の介入トリガー条件と想定インパクト",
        "- **確率が急上昇する警戒条件**: ① USD/JPYの **162.50〜163.50円**（2026年夏介入水準）への急接近、② 日中 **+1.5〜2.0円以上** の一方向急騰、③ 財務省・財務官による『レートチェック』『あらゆる手段を排除しない』等の発言、④ IMM投機筋の明確なネットショート転換加速。",
        "- **実弾介入発生時の想定インパクト**: 過去2024〜2026年の単独介入では **数時間で -3〜-6円（300〜600 Pips）**、協調介入を含む場合は **-7〜-10円規模** の急落が発生しています。160円台でのロング保有時はタイトなリスク管理が不可欠です。",
    ]

    return {
        "engine_label": "内蔵クオンツAI詳細推論エンジン",
        "ai_probability_pct": base_prob,
        "base_probability_pct": base_prob,
        "used_gemini": False,
        "report_md": "\n".join(report_lines),
    }
