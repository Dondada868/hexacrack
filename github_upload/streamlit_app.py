import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, Iterable, Optional

import altair as alt
import pandas as pd
import requests
import streamlit as st

BASE_URL = "https://api.quantdata.us"

FUTURES = {
    "ES": {"name": "S&P 500 E-mini", "proxy": "SPX", "multiplier": 50.0},
    "MES": {"name": "Micro S&P 500", "proxy": "SPX", "multiplier": 5.0},
    "NQ": {"name": "Nasdaq-100 E-mini", "proxy": "NDX", "multiplier": 20.0},
    "MNQ": {"name": "Micro Nasdaq-100", "proxy": "NDX", "multiplier": 2.0},
    "YM": {"name": "Dow E-mini", "proxy": "DJI", "multiplier": 5.0},
    "MYM": {"name": "Micro Dow", "proxy": "DJI", "multiplier": 0.5},
    "RTY": {"name": "Russell 2000 E-mini", "proxy": "RUT", "multiplier": 50.0},
    "M2K": {"name": "Micro Russell 2000", "proxy": "RUT", "multiplier": 5.0},
}


class QuantDataError(RuntimeError):
    pass


def quantdata_post(api_key: str, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    response = requests.post(
        f"{BASE_URL}{path}",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=30,
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.reason)
        except ValueError:
            detail = response.text
        raise QuantDataError(f"QuantData {path}: {response.status_code}: {detail}")
    payload = response.json()
    payload["__headers"] = dict(response.headers)
    return payload


@st.cache_data(ttl=300, show_spinner=False)
def cached_post(api_key: str, path: str, body_json: str) -> Dict[str, Any]:
    return quantdata_post(api_key, path, json.loads(body_json))


def safe_post(api_key: str, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return cached_post(api_key, path, json.dumps(body))
    except QuantDataError as exc:
        return {"data": {}, "__endpoint_error": str(exc)}


def get_api_key() -> str:
    try:
        return os.getenv("QUANTDATA_API_KEY", "") or st.secrets["QUANTDATA_API_KEY"]
    except Exception:
        return os.getenv("QUANTDATA_API_KEY", "")


def iso_datetime(value: Optional[Any]) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value) / 1000, tz=timezone.utc)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def calculate_gex(exposure_map: Dict[str, Any], stock_price: float) -> Dict[str, Any]:
    rows = []
    for expiration, strikes in (exposure_map or {}).items():
        for strike_text, legs in (strikes or {}).items():
            try:
                strike = float(strike_text)
                call = float((legs or {}).get("callExposure") or 0)
                put = float((legs or {}).get("putExposure") or 0)
            except (TypeError, ValueError):
                continue
            rows.append({"Expiration": expiration, "Strike": strike,
                         "Call Exposure": call, "Put Exposure": put,
                         "Net Gamma": call + put})

    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"frame": frame, "totals": pd.DataFrame(), "flip": None,
                "position": "UNCLEAR", "net_total": 0.0, "confidence": "LOW", "crossings": 0}

    totals = frame.groupby("Strike", as_index=False)["Net Gamma"].sum().sort_values("Strike")
    net_total = float(totals["Net Gamma"].sum())
    search = totals[totals["Strike"].between(stock_price * 0.85, stock_price * 1.15)] if stock_price else totals
    search = search[search["Net Gamma"] != 0]

    crossings = []
    values = list(search[["Strike", "Net Gamma"]].itertuples(index=False, name=None))
    for a, b in zip(values, values[1:]):
        xa, ya = float(a[0]), float(a[1])
        xb, yb = float(b[0]), float(b[1])
        if ya * yb < 0:
            flip = xa + (0.0 - ya) * (xb - xa) / (yb - ya)
            crossings.append(flip)

    flip = min(crossings, key=lambda value: abs(value - stock_price)) if crossings else None
    below = float(totals[totals["Strike"] <= stock_price]["Net Gamma"].sum()) if stock_price else 0
    if flip is not None:
        position = "SUPPORTIVE / MEAN REVERTING" if stock_price > flip else "RESISTIVE / TRENDING"
    elif below > 0:
        position = "SUPPORTIVE / MEAN REVERTING"
    elif below < 0:
        position = "RESISTIVE / TRENDING"
    else:
        position = "UNCLEAR"

    confidence = "HIGH" if flip is not None and abs(stock_price - flip) / max(stock_price, 1) < 0.05 else (
        "MEDIUM" if flip is not None or below != 0 else "LOW")
    return {"frame": frame, "totals": totals, "flip": flip, "position": position,
            "net_total": net_total, "confidence": confidence, "crossings": len(crossings)}


def calculate_net_flow(buckets: Dict[str, Any], window_count: int, exclude_latest: bool) -> Dict[str, Any]:
    rows = []
    for timestamp, values in (buckets or {}).items():
        call = float((values or {}).get("netCallPremium") or 0)
        put = float((values or {}).get("netPutPremium") or 0)
        rows.append({"Timestamp": int(timestamp),
                     "Time": datetime.fromtimestamp(int(timestamp) / 1000, tz=timezone.utc),
                     "Call Premium": call, "Put Premium": put,
                     "Net Premium": call + put,
                     "Stock Price": (values or {}).get("stockPrice")})

    frame = pd.DataFrame(rows).sort_values("Timestamp") if rows else pd.DataFrame(
        columns=["Timestamp", "Time", "Call Premium", "Put Premium", "Net Premium", "Stock Price"])
    complete = frame.iloc[:-1].copy() if exclude_latest and len(frame) > 1 else frame.copy()
    selected = complete.tail(max(1, window_count)).copy()

    call = float(selected["Call Premium"].sum())
    put = abs(float(selected["Put Premium"].sum()))
    denominator = call + put
    share = call / denominator if denominator else None
    if share is None:
        bias = "NEUTRAL"
    elif share >= 0.60:
        bias = "BULLISH"
    elif share <= 0.40:
        bias = "BEARISH"
    else:
        bias = "NEUTRAL"

    selected = selected.copy()
    selected["Cumulative Call"] = selected["Call Premium"].cumsum()
    selected["Cumulative Put"] = selected["Put Premium"].cumsum()
    return {"frame": frame, "selected": selected, "call_share": share,
            "put_share": None if share is None else 1 - share, "bias": bias}


def analyze_sweep_or_tape(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    bullish = bearish = 0.0
    count = {"SWEEP": 0, "BLOCK": 0, "SPLIT": 0, "BULLISH": 0, "BEARISH": 0}
    normalized = []
    for row in rows:
        trade_type = str(row.get("tradeConsolidationType") or "").upper()
        sentiment = str(row.get("sentimentType") or "").upper()
        contract = str(row.get("contractType") or "").upper()
        premium = abs(float(row.get("premium") or 0))
        if trade_type in count:
            count[trade_type] += 1

        if "BULLISH" in sentiment or ("BULLISH" not in sentiment and contract == "CALL"):
            category = "BULLISH"
        elif "BEARISH" in sentiment or ("BEARISH" not in sentiment and contract == "PUT"):
            category = "BEARISH"
        else:
            category = "OTHER"

        if trade_type == "SWEEP":
            if category == "BULLISH":
                bullish += premium
                count["BULLISH"] += 1
            elif category == "BEARISH":
                bearish += premium
                count["BEARISH"] += 1
            normalized.append({"Time": iso_datetime(row.get("tradeTime")), "Type": trade_type,
                               "Contract": contract, "Premium": premium, "Category": category})

    sweeps = count["BULLISH"] + count["BEARISH"]
    if sweeps >= 3 and bullish >= bearish * 2:
        bias = "CONFIRMS BULLISH"
    elif sweeps >= 3 and bearish >= bullish * 2:
        bias = "CONFIRMS BEARISH"
    else:
        bias = "NO CONFIRM - WAIT"

    return {"frame": pd.DataFrame(normalized), "bullish_premium": bullish,
            "bearish_premium": bearish, "count": sweeps, "bias": bias,
            "tape_counts": count}


def beginner_gex(gex: Dict[str, Any], stock_price: float) -> str:
    flip = gex["flip"]
    position = gex["position"]
    if position == "SUPPORTIVE / MEAN REVERTING":
        regime = "Price is in or near a zone that may be more mean-reverting."
    elif position == "RESISTIVE / TRENDING":
        regime = "Price is in or near a zone that may allow stronger directional moves."
    else:
        regime = "The GEX picture is unclear."
    if flip is not None:
        return f"{regime} Estimated flip: {flip:,.2f}; proxy price: {stock_price:,.2f}."
    return regime


def beginner_flow(flow: Dict[str, Any]) -> str:
    share = flow["call_share"]
    if share is None:
        return "Net-flow data is unavailable."
    if share >= 0.60:
        return f"About {share:.0%} of recent premium is in calls, suggesting a bullish premium lean."
    if share <= 0.40:
        return f"About {1-share:.0%} of recent premium is in puts, suggesting a bearish premium lean."
    return "Call and put premium are mixed, so net flow is neutral."


def beginner_sweep(sweep: Dict[str, Any]) -> str:
    if sweep["count"] < 3:
        return "No reliable sweep confirmation: fewer than three qualifying sweep rows were found."
    if sweep["bias"] == "CONFIRMS BULLISH":
        return "Bullish sweep premium is at least twice bearish sweep premium."
    if sweep["bias"] == "CONFIRMS BEARISH":
        return "Bearish sweep premium is at least twice bullish sweep premium."
    return "Sweep premium is mixed or does not meet the confirmation threshold."


st.set_page_config(page_title="QuantData Futures Intelligence", layout="wide", initial_sidebar_state="expanded")
st.title("QuantData Futures Intelligence")
st.caption("Research dashboard for GEX, premium flow, sweeps, news, volatility, and futures structure.")

with st.sidebar:
    st.header("Setup")
    input_key = st.text_input("QuantData API key", value=get_api_key(), type="password")
    symbol = st.selectbox("Futures symbol", list(FUTURES), index=0)
    latest_session = st.toggle("Use latest/current session", value=True)
    session_date = None if latest_session else st.date_input("Session date", value=date.today())
    bucket_minutes = st.segmented_control("Net-flow bucket", [1, 5, 15, 30, 60], default=15)
    exclude_latest = st.toggle("Exclude newest incomplete bucket", value=True)
    beginner_mode = st.toggle("Beginner-friendly mode", value=True)
    refresh = st.button("Refresh analysis", type="primary", icon=":material/refresh:", width="stretch")

if not input_key:
    st.warning("Enter your QuantData API key or set QUANTDATA_API_KEY.")
    st.stop()
if not refresh:
    st.info("Configure the dashboard, then select **Refresh analysis**.")
    st.stop()

config = FUTURES[symbol]
proxy = config["proxy"]
date_body = {"sessionDate": session_date.isoformat()} if session_date else {}

try:
    gex_payload = cached_post(input_key, "/v1/options/tool/exposure-by-strike",
                              json.dumps({**date_body, "greekMode": "GAMMA", "representationMode": "RAW",
                                          "filter": {"ticker": proxy}}))
    gex_entry = gex_payload.get("data", {}).get(proxy, {})
    stock_price = float(gex_entry.get("stockPrice") or 0)
    gex = calculate_gex(gex_entry.get("exposureMap", {}), stock_price)

    net_payload = cached_post(input_key, "/v1/options/tool/net-drift",
                              json.dumps({**date_body, "aggregationPeriod": f"{bucket_minutes}m",
                                          "filter": {"ticker": proxy}}))
    flow = calculate_net_flow(net_payload.get("data", {}), max(4, 60 // bucket_minutes), exclude_latest)

    tape_payload = safe_post(input_key, "/v1/options/tool/order-flow/consolidated",
                             {**date_body, "filter": {"ticker": proxy}, "size": 100,
                              "sort": {"field": "premium", "direction": "DESCENDING"}})
    sweep = analyze_sweep_or_tape(tape_payload.get("data", []))

    iv_payload = safe_post(input_key, "/v1/options/tool/iv-rank",
                           {"filter": {"ticker": proxy}, "lookBackPeriod": 30, "maturity": 30})
    iv_sessions = iv_payload.get("data", {})
    iv_last_session = iv_sessions[max(iv_sessions)] if iv_sessions else {}
    iv_map = iv_last_session.get("contractTypeToIVData", {})
    iv_leg = iv_map.get("CALL") or iv_map.get("PUT") or {}
    iv_low = iv_leg.get("windowMinIv")
    iv_high = iv_leg.get("windowMaxIv")
    iv_last = iv_leg.get("lastIv")
    iv_rank = None
    if iv_low is not None and iv_high is not None and iv_last is not None and float(iv_high) != float(iv_low):
        iv_rank = (float(iv_last) - float(iv_low)) / (float(iv_high) - float(iv_low))

    news_payload = safe_post(input_key, "/v1/news/tool/news-articles",
                             {"timeRange": {"startTime": (datetime.now(timezone.utc) - timedelta(hours=24)).isoformat(timespec="seconds"),
                                             "endTime": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                              "filter": {"tickers": [proxy]}, "size": 100})
    articles = news_payload.get("data", [])

except (QuantDataError, requests.RequestException) as exc:
    st.error(str(exc))
    st.stop()

news_active = False
for article in articles:
    text = f"{article.get('title', '')} {' '.join(article.get('topics', []) or [])}".upper()
    if any(term in text for term in ("FOMC", "CPI", "NFP", "NONFARM", "GDP", "POWELL", "FEDERAL RESERVE")):
        news_active = True

state = "NO TRADE" if news_active else (
    "BULLISH" if gex["position"] == "SUPPORTIVE / MEAN REVERTING" and flow["bias"] == "BULLISH" else
    "BEARISH" if gex["position"] == "RESISTIVE / TRENDING" and flow["bias"] == "BEARISH" else
    "NEUTRAL - WAIT")

st.subheader(f"{symbol} · {config['name']} · proxy {proxy}")

if beginner_mode:
    with st.container(border=True):
        st.subheader("Plain-English summary")
        st.markdown(f"**Overall:** {state}")
        st.markdown(f"**GEX:** {beginner_gex(gex, stock_price)}")
        st.markdown(f"**Net flow:** {beginner_flow(flow)}")
        st.markdown(f"**Tape:** {beginner_sweep(sweep)}")
        st.markdown("**News:** " + ("Stand aside: a high-impact keyword was detected in recent ticker news." if news_active else "No matching high-impact news keyword was detected in the recent window."))
        st.caption("This explains the data; it does not place an order or guarantee performance.")

    with st.expander("Beginner Greek glossary"):
        st.markdown("""
- **GEX/Gamma:** options exposure that can influence dealer hedging.
- **GEX flip:** a price area where aggregated gamma behavior changes.
- **Net flow:** recent call premium compared with put premium.
- **IV:** market estimate of future price movement.
- **Sweep:** an urgent-looking multi-exchange order.
- **Futures gamma:** an approximate options-gamma-to-futures-scale conversion, not hedge-size advice.
""")

with st.container(horizontal=True):
    st.metric("Bias", state, border=True)
    st.metric("GEX position", gex["position"], border=True)
    st.metric("Net flow", flow["bias"], border=True)
    st.metric("Sweep/tape", sweep["bias"], border=True)

if sweep["count"] == 0:
    st.warning("No qualifying sweep rows were returned; the app cannot confirm sweep direction. It continues using GEX and net flow.")
if not articles:
    st.info("No matching news rows were returned in the 24-hour ticker window. Recheck an economic calendar directly.")

left, right = st.columns(2)
with left:
    with st.container(border=True):
        st.subheader("Net premium drift")
        drift = flow["selected"]
        if not drift.empty:
            chart_data = drift[["Time", "Cumulative Call", "Cumulative Put"]].melt("Time", var_name="Leg", value_name="Premium")
            chart = alt.Chart(chart_data).mark_line(point=True).encode(
                x=alt.X("Time:T", title="Time"), y=alt.Y("Premium:Q", title="Cumulative premium ($)"),
                color="Leg:N", tooltip=["Time:T", "Leg:N", alt.Tooltip("Premium:Q", format="$,.0f")])
            st.altair_chart(chart, alt="Cumulative call and put premium drift", width="stretch")
        else:
            st.info("No net-flow buckets were returned.")

with right:
    with st.container(border=True):
        st.subheader("GEX by strike")
        if not gex["totals"].empty:
            gex_chart = gex["totals"].copy()
            gex_chart["Direction"] = gex_chart["Net Gamma"].apply(lambda value: "Positive" if value >= 0 else "Negative")
            chart = alt.Chart(gex_chart).mark_bar().encode(
                x=alt.X("Strike:Q", title="Strike"), y=alt.Y("Net Gamma:Q", title="Net gamma exposure"),
                color=alt.Color("Direction:N", scale=alt.Scale(domain=["Positive", "Negative"], range=["#24a148", "#da1e28"])),
                tooltip=["Strike:Q", alt.Tooltip("Net Gamma:Q", format=",.2f")])
            st.altair_chart(chart, alt="Net gamma exposure by strike", width="stretch")
        else:
            st.info("No GEX strike data was returned.")

v1, v2, v3 = st.columns(3)
v1.metric("GEX flip", "Not found" if gex["flip"] is None else f"{gex['flip']:,.2f}", gex["confidence"] + " confidence", border=True)
v2.metric("Call premium share", "N/A" if flow["call_share"] is None else f"{flow['call_share']:.1%}", border=True)
v3.metric("IV rank", "N/A" if iv_rank is None else f"{iv_rank:.1%}", border=True)

st.markdown("#### Data-quality audit")
quality = pd.DataFrame([
    {"Surface": "GEX", "Status": "OK" if not gex["totals"].empty else "Missing", "Rows": len(gex["totals"])},
    {"Surface": "Net flow", "Status": "OK" if not flow["frame"].empty else "Missing", "Rows": len(flow["frame"])},
    {"Surface": "Sweep/tape", "Status": "OK" if sweep["count"] else "No qualifying sweeps", "Rows": sweep["count"]},
    {"Surface": "News", "Status": "OK" if articles else "No matching rows", "Rows": len(articles)},
])
st.dataframe(quality, hide_index=True, alt="QuantData surface availability and row counts")

with st.expander("Methodology and limits"):
    st.markdown("""
- GEX is an approximate exposure view, not a verified dealer hedge model.
- Futures gamma conversion is descriptive and is not hedge-size advice.
- Net flow uses complete time buckets, but the selected window can omit recent activity.
- Sweeps require at least three rows and a 2:1 premium ratio.
- News text classification is not an authoritative economic-calendar kill switch.
- This app is for research, not guaranteed trading decisions.
""")
