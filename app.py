import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import re
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Literal, List


# ====================== DATA QUALITY ENGINE ======================

@dataclass
class DQCheckResult:
    check_name: str
    status: Literal["PASS", "WARN", "FAIL", "INFO"]
    metric: str
    detail: str
    affected_rows: List[int] = field(default_factory=list)


def dq_check_completeness(df: pd.DataFrame) -> DQCheckResult:
    """CHECK 1 — Completeness: critical columns must not be mostly null."""
    critical = ["Date", "Customer", "Amount"]
    worst_col, worst_pct = None, 0.0
    for col in critical:
        if col in df.columns:
            pct = df[col].isna().mean() * 100
            if pct > worst_pct:
                worst_pct, worst_col = pct, col
    if worst_pct > 20:
        status = "FAIL"
    elif worst_pct > 5:
        status = "WARN"
    else:
        status = "PASS"
    return DQCheckResult(
        check_name="Completeness",
        status=status,
        metric=f"{100 - worst_pct:.0f}%",
        detail=f"Worst column: {worst_col} ({worst_pct:.1f}% null)" if worst_col else "All key columns complete",
        affected_rows=[],
    )


def dq_check_consistency(df: pd.DataFrame) -> DQCheckResult:
    """CHECK 2 — Consistency: Amount ~ Qty * Rate within 1% tolerance."""
    if not {"Quantity", "Rate", "Amount"}.issubset(df.columns):
        return DQCheckResult("Consistency", "INFO", "N/A", "Qty/Rate columns unavailable")
    mask = df["Quantity"].notna() & df["Rate"].notna() & (df["Rate"] > 0) & (df["Amount"] > 0)
    sub = df[mask].copy()
    if sub.empty:
        return DQCheckResult("Consistency", "INFO", "N/A", "No rows with Qty and Rate")
    sub["_expected"] = sub["Quantity"] * sub["Rate"]
    sub["_delta_pct"] = ((sub["Amount"] - sub["_expected"]).abs() / sub["Amount"]) * 100
    bad = sub[sub["_delta_pct"] > 1]
    pct_ok = (1 - len(bad) / len(sub)) * 100
    status = "WARN" if len(bad) > 0 else "PASS"
    return DQCheckResult(
        check_name="Consistency",
        status=status,
        metric=f"{pct_ok:.0f}%",
        detail=f"{len(bad)} rows where Amount != Qty*Rate (>1% delta)",
        affected_rows=bad.index.tolist(),
    )


def dq_check_anomalies(df: pd.DataFrame, sigma: float = 3.0) -> DQCheckResult:
    """CHECK 3 — Anomaly Detection: flag amounts > N sigma from mean."""
    if "Amount" not in df.columns or df["Amount"].dropna().empty:
        return DQCheckResult("Anomalies", "INFO", "0", "No amount data")
    amounts = df["Amount"].dropna()
    if len(amounts) < 5:
        return DQCheckResult("Anomalies", "INFO", "0", "Too few rows to detect anomalies")
    z_scores = (amounts - amounts.mean()) / amounts.std()
    flagged_idx = z_scores[z_scores.abs() > sigma].index.tolist()
    status = "WARN" if flagged_idx else "PASS"
    return DQCheckResult(
        check_name="Anomalies",
        status=status,
        metric=str(len(flagged_idx)),
        detail=f"{len(flagged_idx)} rows with z-score > {sigma:.0f} (unusually large/small amounts)",
        affected_rows=flagged_idx,
    )


def dq_check_duplicates(df: pd.DataFrame) -> DQCheckResult:
    """CHECK 4 — Duplicate Voucher Numbers."""
    if "Voucher_No" not in df.columns:
        return DQCheckResult("Duplicates", "INFO", "0", "Voucher_No column unavailable")
    valid = df["Voucher_No"].dropna().replace("", np.nan).dropna()
    dupes = valid[valid.duplicated(keep=False)]
    n_dupes = dupes.nunique()
    status = "WARN" if n_dupes > 0 else "PASS"
    return DQCheckResult(
        check_name="Duplicates",
        status=status,
        metric=str(n_dupes),
        detail=f"{n_dupes} voucher numbers appear more than once",
        affected_rows=[],
    )


def dq_check_date_continuity(df: pd.DataFrame) -> DQCheckResult:
    """CHECK 5 — Date Continuity: detect gaps > 7 days in the date series."""
    if "Date" not in df.columns or df["Date"].dropna().empty:
        return DQCheckResult("Date Continuity", "INFO", "0 gaps", "No date data")
    dates = df["Date"].dropna().dt.normalize().unique()
    if len(dates) < 2:
        return DQCheckResult("Date Continuity", "INFO", "0 gaps", "Too few dates")
    dates_sorted = np.sort(dates)
    gaps = []
    for i in range(1, len(dates_sorted)):
        delta = (dates_sorted[i] - dates_sorted[i - 1]).astype("timedelta64[D]").astype(int)
        if delta > 7:
            gaps.append(delta)
    status = "INFO" if gaps else "PASS"
    detail = f"{len(gaps)} gaps >7 days found (longest: {max(gaps)} days)" if gaps else "Date series is continuous"
    return DQCheckResult("Date Continuity", status, f"{len(gaps)} gap(s)", detail)


def compute_dq_score(results: List[DQCheckResult]) -> float:
    """Convert check results to a 0-100 quality score."""
    weights = {"PASS": 100, "INFO": 85, "WARN": 60, "FAIL": 10}
    if not results:
        return 0.0
    return sum(weights.get(r.status, 50) for r in results) / len(results)


def run_dq_engine(df: pd.DataFrame):
    """Run all 5 checks and return (results_list, score, quarantine_df)."""
    results = [
        dq_check_completeness(df),
        dq_check_consistency(df),
        dq_check_anomalies(df),
        dq_check_duplicates(df),
        dq_check_date_continuity(df),
    ]
    score = compute_dq_score(results)

    # Build quarantine from FAIL/WARN rows
    bad_indices = set()
    fail_reasons = {}
    for r in results:
        if r.status in ("FAIL", "WARN") and r.affected_rows:
            for idx in r.affected_rows:
                bad_indices.add(idx)
                fail_reasons[idx] = fail_reasons.get(idx, []) + [f"{r.check_name}({r.status})"]

    if bad_indices and all(c in df.columns for c in ["Date", "Customer", "Voucher_No", "Amount"]):
        qdf = df.loc[list(bad_indices), ["Date", "Customer", "Voucher_No", "Amount"]].copy()
        qdf["Failure_Reason"] = [", ".join(fail_reasons.get(i, ["Unknown"])) for i in qdf.index]
        qdf["Severity"] = qdf["Failure_Reason"].apply(
            lambda x: "FAIL" if "FAIL" in x else "WARN"
        )
        qdf["Timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M")
        qdf = qdf.reset_index(drop=True)
    else:
        qdf = pd.DataFrame(columns=["Date", "Customer", "Voucher_No", "Amount",
                                     "Failure_Reason", "Severity", "Timestamp"])

    return results, score, qdf


def render_dq_banner(results: List[DQCheckResult], score: float, n_quarantine: int):
    """Render a modern Data Quality Score Card with visual indicators."""
    import streamlit.components.v1 as components

    statuses = [r.status for r in results]
    if "FAIL" in statuses:
        overall_label, label_color = "FAIL", "#DC2626"
    elif "WARN" in statuses:
        overall_label, label_color = "WARN", "#D97706"
    else:
        overall_label, label_color = "PASS", "#059669"

    sconf = {
        "PASS": ("#ECFDF5", "#059669", "#A7F3D0", "#059669", "Pass"),
        "WARN": ("#FFFBEB", "#B45309", "#FDE68A", "#F59E0B", "Warn"),
        "FAIL": ("#FEF2F2", "#B91C1C", "#FECACA", "#DC2626", "Fail"),
        "INFO": ("#EFF6FF", "#1D4ED8", "#BFDBFE", "#3B82F6", "Info"),
    }

    # Build check cards via string concat (no f-string CSS brace conflicts)
    cards_html = ""
    for r in results:
        bg, text, border, dot, lbl = sconf.get(r.status, sconf["INFO"])
        cards_html += (
            '<div style="background:' + bg + ';border:1.5px solid ' + border + ';border-radius:12px;'
            'padding:12px 16px;min-width:120px;flex:1;">'
            '<div style="display:flex;align-items:center;gap:6px;margin-bottom:6px;">'
            '<div style="width:9px;height:9px;border-radius:50%;background:' + dot + ';flex-shrink:0;'
            'box-shadow:0 0 0 3px ' + border + ';"></div>'
            '<span style="font-size:10px;font-weight:800;text-transform:uppercase;'
            'letter-spacing:1px;color:' + text + ';">' + lbl + '</span>'
            '</div>'
            '<div style="font-size:11px;font-weight:600;color:#64748B;margin-bottom:2px;">' + r.check_name + '</div>'
            '<div style="font-size:22px;font-weight:800;color:' + dot + ';line-height:1;">' + r.metric + '</div>'
            '</div>'
        )

    # Arc ring via SVG (safe, no f-string)
    pct = min(max(score, 0), 100)
    circ = 175.9  # 2 * pi * 28
    offset = round(circ * (1 - pct / 100), 1)
    score_int = str(int(round(score)))

    html = (
        '<div style="background:#FFFFFF;border:1.5px solid #E2E8F0;border-radius:16px;'
        'padding:20px 24px;margin-bottom:4px;box-shadow:0 2px 12px rgba(0,0,0,0.06);">'
        '<div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap;">'

        # Ring + label block
        '<div style="display:flex;align-items:center;gap:16px;flex-shrink:0;">'
        '<div style="position:relative;width:80px;height:80px;">'
        '<svg width="80" height="80" viewBox="0 0 80 80" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="40" cy="40" r="32" fill="none" stroke="#F1F5F9" stroke-width="8"/>'
        '<circle cx="40" cy="40" r="32" fill="none" stroke="' + label_color + '" stroke-width="8"'
        ' stroke-linecap="round"'
        ' stroke-dasharray="201.1"'
        ' stroke-dashoffset="' + str(round(201.1 * (1 - pct / 100), 1)) + '"'
        ' transform="rotate(-90 40 40)"/>'
        '</svg>'
        '<div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);text-align:center;">'
        '<div style="font-size:15px;font-weight:800;color:' + label_color + ';line-height:1;">' + score_int + '%</div>'
        '</div>'
        '</div>'
        '<div>'
        '<div style="font-size:10px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;color:#94A3B8;">DATA QUALITY</div>'
        '<div style="margin-top:5px;">'
        '<span style="background:' + label_color + ';color:#fff;font-size:11px;font-weight:800;'
        'padding:4px 14px;border-radius:20px;letter-spacing:0.5px;">' + overall_label + '</span>'
        '</div>'
        '<div style="font-size:11px;color:#94A3B8;margin-top:6px;">' + str(n_quarantine) + ' rows flagged</div>'
        '</div>'
        '</div>'

        # Cards
        '<div style="display:flex;gap:8px;flex-wrap:wrap;flex:1;min-width:0;">'
        + cards_html +
        '</div>'

        '</div>'
        '</div>'
    )

    st.markdown(html, unsafe_allow_html=True)

st.set_page_config(
    page_title="Mangla Sales Intelligence",
    layout="wide",
    page_icon="📊",
    initial_sidebar_state="expanded"
)

# ── PREMIUM THEME CSS ────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif !important;
    }
    
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    /* ── Sidebar Premium Dark ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%) !important;
        border-right: 1px solid rgba(255,255,255,0.1);
    }
    [data-testid="stSidebar"] * { color: #CBD5E1 !important; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] strong { color: #F1F5F9 !important; }
    
    [data-testid="stSidebar"] .stSelectbox > div > div,
    [data-testid="stSidebar"] .stNumberInput > div > div > input {
        background: #1E293B !important;
        border: 1px solid #334155 !important;
        color: #F1F5F9 !important;
    }

    /* ── Executive Tabs ── */
    [data-testid="stTabs"] [role="tablist"] {
        border-bottom: 2px solid #E2E8F0;
        gap: 8px;
        padding: 0 4px;
    }
    [data-testid="stTabs"] button[role="tab"] {
        font-size: 14px;
        font-weight: 600;
        color: #64748B;
        padding: 12px 24px;
        border-radius: 8px 8px 0 0;
        border: none;
        background: transparent;
        transition: all 0.2s ease;
    }
    [data-testid="stTabs"] button[role="tab"]:hover {
        color: #1E293B;
        background: #F8FAFC;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #0F172A;
        font-weight: 700;
        background: linear-gradient(to bottom, #FFFFFF, #F8FAFC);
        border-bottom: 3px solid #D97706;
        box-shadow: 0 -2px 8px rgba(0,0,0,0.05);
    }

    /* ── Premium Metric Cards ── */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #FFFFFF 0%, #F8FAFC 100%);
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        border-color: #CBD5E1;
    }
    [data-testid="stMetric"] label {
        font-size: 11px !important;
        font-weight: 700 !important;
        letter-spacing: 1.2px !important;
        text-transform: uppercase !important;
        color: #64748B !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 28px !important;
        font-weight: 800 !important;
        color: #0F172A !important;
    }

    /* ── Input Fields ── */
    .stTextInput > div > div > input,
    .stSelectbox > div > div,
    .stMultiSelect > div > div {
        border-radius: 8px !important;
        border: 1.5px solid #E2E8F0 !important;
        background: #FFFFFF !important;
        transition: all 0.2s;
    }
    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div:focus-within {
        border-color: #D97706 !important;
        box-shadow: 0 0 0 3px rgba(217, 119, 6, 0.1) !important;
    }

    /* ── Multi-select Tags ── */
    [data-baseweb="tag"] {
        background: linear-gradient(135deg, #FEF3C7, #FDE68A) !important;
        border: 1px solid #F59E0B !important;
        color: #92400E !important;
        font-weight: 600 !important;
    }

    /* ── DataFrames ── */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        overflow: hidden;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }

    /* ── Buttons ── */
    [data-testid="stDownloadButton"] button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        border: 2px solid #D97706 !important;
        color: #D97706 !important;
        background: #FFFFFF !important;
        transition: all 0.3s !important;
    }
    [data-testid="stDownloadButton"] button:hover {
        background: #D97706 !important;
        color: #FFFFFF !important;
        transform: translateY(-1px);
        box-shadow: 0 4px 8px rgba(217, 119, 6, 0.3) !important;
    }

    /* ── Radio Buttons ── */
    [data-testid="stRadio"] label { 
        font-size: 13px !important; 
        font-weight: 500 !important;
        color: #475569 !important;
    }
    [data-testid="stRadio"] [aria-checked="true"] + div { 
        color: #0F172A !important; 
        font-weight: 700 !important; 
    }

    /* ── Dividers ── */
    hr { 
        border-color: #E2E8F0 !important; 
        margin: 1.5rem 0 !important; 
    }
</style>
""", unsafe_allow_html=True)


# ====================== UTILITIES ======================
def get_col(df, keywords, required=True):
    """Find column by multiple keyword matches (case-insensitive)."""
    matches = [c for c in df.columns if any(k.lower() in str(c).lower() for k in keywords)]
    if matches:
        return matches[0]
    if required:
        raise ValueError(f"Column not found: {keywords}. Available: {list(df.columns)}")
    return None

def parse_order_info(raw_str):
    if not raw_str or str(raw_str).strip() in ('', 'nan', 'None', '-'):
        return None, None
    raw = str(raw_str).strip()
    lower = raw.lower()
    if 'dt.' in lower:
        idx = lower.index('dt.')
        order_no   = raw[:idx].strip().rstrip(',').strip() or None
        order_date = raw[idx + 3:].strip() or None
    else:
        order_no   = raw or None
        order_date = None
    return order_no, order_date

def parse_value_unit(val):
    if pd.isna(val):
        return np.nan, None
    s = str(val).strip()
    if s.lower() in ("", "nan", "none", "-"):
        return np.nan, None
    s = s.replace(",", "")
    m = re.search(r"(-?\d+(?:\.\d+)?)", s)
    if not m:
        return np.nan, None
    num = float(m.group(1))
    unit = None
    if "/" in s:
        unit = s.split("/", 1)[1].strip().strip(".")
    else:
        tail = s[m.end():].strip().strip(".")
        if tail:
            unit = tail.split()[0]
    return num, (unit if unit else None)

def is_blank(val):
    return pd.isna(val) or str(val).strip() in ('', 'nan', 'None', '-')

def fmt_inr(val):
    try:
        return f"₹{float(val):,.0f}"
    except Exception:
        return "₹0"


# ====================== CORE PARSER ======================
def clean_tally_data(df, source_unit):
    """
    Parse Tally Sales Register CSV into a clean, analytics-ready DataFrame.
    Guarantees ALL of these columns exist (even if empty):
      Date, Customer, Voucher_No, Order_No, Order_Date, Order_Ref,
      Reference_Type, Narration, Item, Item_Detail, Quantity, Qty_Unit,
      Rate, Rate_Unit, Amount, Source_Unit
    """
    if df.empty:
        # Return empty DataFrame with guaranteed columns
        cols = [
            'Date', 'Customer', 'Voucher_No', 'Order_No', 'Order_Date', 'Order_Ref',
            'Reference_Type', 'Narration', 'Item', 'Item_Detail', 'Quantity', 'Qty_Unit',
            'Rate', 'Rate_Unit', 'Amount', 'Source_Unit'
        ]
        return pd.DataFrame(columns=cols)

    df = df.copy()
    df.columns = df.columns.str.strip()

    # Try to find standard Tally columns (with fallbacks)
    date_col   = get_col(df, ['Date', 'Vch Date', 'Voucher Date'], required=False)
    part_col   = get_col(df, ['Particulars', 'Account', 'Party', 'Name'], required=False)
    amount_col = get_col(df, ['Gross', 'Amount', 'Value', 'Total'], required=False)
    vch_col    = get_col(df, ['Voucher No', 'Vch No'],   required=False)
    qty_col    = get_col(df, ['Quantity', 'Qty'],         required=False)
    rate_col   = get_col(df, ['Rate'],                    required=False)
    narr_col   = get_col(df, ['Narration'],               required=False)
    order_col  = get_col(df, ['Order No', 'Ord No'],      required=False)

    # Parse date
    if date_col and date_col in df.columns:
        df['_date'] = pd.to_datetime(df[date_col], errors='coerce', dayfirst=True)
    else:
        df['_date'] = pd.NaT

    # Parse amount
    if amount_col and amount_col in df.columns:
        df['_amount'] = pd.to_numeric(
            df[amount_col].astype(str)
                          .str.replace(',', '', regex=False)
                          .str.replace(r'[^0-9.\-]', '', regex=True),
            errors='coerce')
    else:
        df['_amount'] = np.nan

    # Parse quantity + unit
    if qty_col and qty_col in df.columns:
        qp = df[qty_col].apply(parse_value_unit)
        df['_qty']      = qp.apply(lambda x: x[0])
        df['_qty_unit'] = qp.apply(lambda x: x[1])
    else:
        df['_qty'] = np.nan
        df['_qty_unit'] = None

    # Parse rate + unit
    if rate_col and rate_col in df.columns:
        rp = df[rate_col].apply(parse_value_unit)
        df['_rate']      = rp.apply(lambda x: x[0])
        df['_rate_unit'] = rp.apply(lambda x: x[1])
    else:
        df['_rate'] = np.nan
        df['_rate_unit'] = None

    # Compute amount if missing: Qty × Rate
    df['_amount'] = df['_amount'].fillna(df['_qty'].fillna(0) * df['_rate'].fillna(0))

    # Extract voucher, party, order raw, narration raw
    df['_vch']       = df[vch_col].astype(str).str.strip().replace({'nan':'','None':''}) if vch_col and vch_col in df.columns else ''
    df['_part']      = df[part_col].astype(str).str.strip().replace({'nan':'','None':''}) if part_col and part_col in df.columns else ''
    df['_order_raw'] = df[order_col].astype(str).str.strip().replace({'nan':'','None':''}) if order_col and order_col in df.columns else ''
    df['_narr_raw']  = df[narr_col].astype(str).str.strip().replace({'nan':'','None':''}) if narr_col and narr_col in df.columns else ''

    # Heuristic row classification (works even if headers are missing)
    has_date = df['_date'].notna()
    has_vch  = df['_vch'] != ''
    has_qty  = df['_qty'].notna()
    has_part = df['_part'] != ''

    # A row is an "invoice header" if it has a date OR a voucher number
    is_invoice = has_date | has_vch
    # A row is an "item line" if it has quantity AND a party/particular
    is_item    = (~is_invoice) & has_qty  & has_part
    # A row is a "description continuation" (extra text lines under an item)
    is_desc    = (~is_invoice) & ~has_qty & has_part

    df['_row_type'] = 'skip'
    df.loc[is_invoice, '_row_type'] = 'invoice'
    df.loc[is_item,    '_row_type'] = 'item'
    df.loc[is_desc,    '_row_type'] = 'description'

    # Process rows into a clean output list
    rows_out = []
    i, n = 0, len(df)
    ctx_customer = None
    ctx_vch = None
    ctx_date = pd.NaT
    ctx_order_no = None
    ctx_order_date = None
    ctx_narration = None
    ctx_order_ref = '—'
    ctx_ref_type  = 'None'

    while i < n:
        row = df.iloc[i]
        rtype = row['_row_type']

        if rtype == 'invoice':
            # Capture context from invoice header
            ctx_customer = row['_part'] if row['_part'] else ctx_customer
            if pd.notna(row['_date']):
                ctx_date = row['_date']
            ctx_vch = row['_vch'] if row['_vch'] else None

            order_raw = row['_order_raw']
            narr_raw  = row['_narr_raw']
            rate_val  = row['_rate']
            qty_val   = row['_qty']
            amt_val   = row['_amount']

            # Determine how to set order/narration context
            narration_only = (
                is_blank(order_raw)
                and not is_blank(narr_raw)
                and is_blank(rate_val)
                and (not is_blank(qty_val) or (not np.isnan(amt_val) if isinstance(amt_val, float) else False))
            )

            if narration_only:
                # Treat narration as the reference when no order number exists
                ctx_order_no = ctx_order_date = None
                ctx_narration = str(narr_raw).strip()
                ctx_order_ref = ctx_narration
                ctx_ref_type  = 'Narration (fallback)'

            elif not is_blank(order_raw):
                o_no, o_dt = parse_order_info(order_raw)
                ctx_order_no  = o_no
                ctx_order_date = o_dt
                ctx_narration  = str(narr_raw).strip() if not is_blank(narr_raw) else None
                if not is_blank(o_no):
                    ctx_order_ref = f"{o_no} dt. {o_dt}" if not is_blank(o_dt) else str(o_no)
                    ctx_ref_type  = 'Order No.'
                else:
                    ctx_order_ref = ctx_narration or '—'
                    ctx_ref_type  = 'Narration (fallback)' if ctx_narration else 'None'
            else:
                ctx_order_no = ctx_order_date = None
                ctx_narration = str(narr_raw).strip() if not is_blank(narr_raw) else None
                ctx_order_ref = ctx_narration or '—'
                ctx_ref_type  = 'Narration (fallback)' if ctx_narration else 'None'

            i += 1
            continue

        if rtype == 'item':
            # Collect description continuation lines
            desc_parts = []
            j = i + 1
            while j < n and df.iloc[j]['_row_type'] == 'description':
                desc_parts.append(df.iloc[j]['_part'])
                j += 1

            rows_out.append({
                'Date'          : ctx_date,
                'Customer'      : ctx_customer,
                'Voucher_No'    : ctx_vch,
                'Order_No'      : ctx_order_no,
                'Order_Date'    : ctx_order_date,
                'Order_Ref'     : ctx_order_ref,
                'Reference_Type': ctx_ref_type,
                'Narration'     : ctx_narration,
                'Item'          : row['_part'],
                'Item_Detail'   : ' | '.join(desc_parts),
                'Quantity'      : row['_qty'],
                'Qty_Unit'      : row['_qty_unit'],
                'Rate'          : row['_rate'],
                'Rate_Unit'     : row['_rate_unit'],
                'Amount'        : row['_amount'],
                'Source_Unit'   : source_unit,
            })
            i = j
            continue

        i += 1

    if not rows_out:
        # Return empty DataFrame with guaranteed columns
        cols = [
            'Date', 'Customer', 'Voucher_No', 'Order_No', 'Order_Date', 'Order_Ref',
            'Reference_Type', 'Narration', 'Item', 'Item_Detail', 'Quantity', 'Qty_Unit',
            'Rate', 'Rate_Unit', 'Amount', 'Source_Unit'
        ]
        return pd.DataFrame(columns=cols)

    result = pd.DataFrame(rows_out)

    # Filter out obviously invalid rows (optional but safe)
    result = result[(result['Amount'] > 0) | (result['Quantity'].notna() & (result['Quantity'] > 0))]

    # Ensure all expected columns exist (fill missing with NaN / None)
    expected_cols = [
        'Date', 'Customer', 'Voucher_No', 'Order_No', 'Order_Date', 'Order_Ref',
        'Reference_Type', 'Narration', 'Item', 'Item_Detail', 'Quantity', 'Qty_Unit',
        'Rate', 'Rate_Unit', 'Amount', 'Source_Unit'
    ]
    for col in expected_cols:
        if col not in result.columns:
            result[col] = pd.NA

    # Reorder to a consistent order
    result = result[expected_cols]

    return result


# ====================== PHASE 2: PIPELINE ORCHESTRATION ======================

@dataclass
class StageResult:
    name        : str
    status      : Literal["success", "warning", "failed", "skipped"]
    rows_in     : int
    rows_out    : int
    rows_dropped: int
    duration_ms : int
    errors      : List[str] = field(default_factory=list)
    warnings    : List[str] = field(default_factory=list)


@dataclass
class RunRecord:
    run_id       : str
    timestamp    : str
    source_files : List[str]
    total_rows   : int
    dq_score     : float
    duration_ms  : int
    status       : str
    stage_results: List[StageResult] = field(default_factory=list)


def run_pipeline(raw_dfs_with_names):
    """
    Orchestrate Ingest -> Validate -> Transform -> Aggregate.
    Returns (final_df, list[StageResult], RunRecord).
    """
    import time
    import uuid
    t_total_start = time.time()
    run_id = str(uuid.uuid4())[:6]
    timestamp = datetime.now().strftime("%H:%M:%S")
    source_files = [name for _, name in raw_dfs_with_names]
    stage_results = []

    # ── STAGE 1: Ingest ──
    t0 = time.time()
    bronze_frames = []
    ingest_errors = []
    for raw_df, unit_name in raw_dfs_with_names:
        try:
            bronze_frames.append((raw_df.copy(), unit_name))
        except Exception as e:
            ingest_errors.append(str(e))
    rows_in_ingest = sum(len(df) for df, _ in bronze_frames)
    stage_results.append(StageResult(
        name="Ingest", status="success" if not ingest_errors else "warning",
        rows_in=rows_in_ingest, rows_out=rows_in_ingest, rows_dropped=0,
        duration_ms=int((time.time() - t0) * 1000), errors=ingest_errors,
    ))

    if not bronze_frames:
        sr = StageResult("Validate","skipped",0,0,0,0,["No data to validate"])
        stage_results.append(sr)
        stage_results.append(StageResult("Transform","skipped",0,0,0,0,["Upstream failed"]))
        stage_results.append(StageResult("Aggregate","skipped",0,0,0,0,["Upstream failed"]))
        rec = RunRecord(run_id, timestamp, source_files, 0, 0.0, 0, "failed", stage_results)
        return pd.DataFrame(), stage_results, rec

    # ── STAGE 2: Validate (schema check on raw rows) ──
    t0 = time.time()
    val_warnings = []
    total_raw = sum(len(df) for df, _ in bronze_frames)
    for df, name in bronze_frames:
        cols_lower = [c.lower() for c in df.columns]
        if not any("date" in c or "vch" in c for c in cols_lower):
            val_warnings.append(f"{name}: no Date/Voucher column detected")
        if not any("gross" in c or "amount" in c or "value" in c for c in cols_lower):
            val_warnings.append(f"{name}: no Amount column detected")
    stage_results.append(StageResult(
        name="Validate",
        status="warning" if val_warnings else "success",
        rows_in=total_raw, rows_out=total_raw, rows_dropped=0,
        duration_ms=int((time.time() - t0) * 1000), warnings=val_warnings,
    ))

    # ── STAGE 3: Transform (clean_tally_data per unit) ──
    t0 = time.time()
    silver_frames = []
    transform_errors = []
    rows_in_transform = total_raw
    for raw_df, unit_name in bronze_frames:
        try:
            cleaned = clean_tally_data(raw_df, unit_name)
            if not cleaned.empty:
                silver_frames.append(cleaned)
        except Exception as e:
            transform_errors.append(f"{unit_name}: {e}")
    rows_out_transform = sum(len(df) for df in silver_frames)
    stage_results.append(StageResult(
        name="Transform",
        status="failed" if transform_errors and not silver_frames
               else ("warning" if transform_errors else "success"),
        rows_in=rows_in_transform, rows_out=rows_out_transform,
        rows_dropped=rows_in_transform - rows_out_transform,
        duration_ms=int((time.time() - t0) * 1000), errors=transform_errors,
    ))

    if not silver_frames:
        stage_results.append(StageResult("Aggregate","skipped",0,0,0,0,["No silver data"]))
        rec = RunRecord(run_id, timestamp, source_files, 0, 0.0,
                        int((time.time()-t_total_start)*1000), "failed", stage_results)
        return pd.DataFrame(), stage_results, rec

    # ── STAGE 4: Aggregate (build gold KPI tables) ──
    t0 = time.time()
    silver_df = pd.concat(silver_frames, ignore_index=True)
    rows_in_agg = len(silver_df)
    # Gold layer: pre-compute common aggregations into session state
    gold = {
        "monthly_revenue": (
            silver_df.dropna(subset=["Date"])
            .groupby(silver_df.dropna(subset=["Date"])["Date"].dt.to_period("M"))["Amount"]
            .sum()
        ),
        "customer_revenue": silver_df.groupby("Customer")["Amount"].sum().sort_values(ascending=False),
        "item_revenue"    : silver_df.groupby("Item")["Amount"].sum().sort_values(ascending=False),
        "unit_revenue"    : silver_df.groupby("Source_Unit")["Amount"].sum(),
    }
    stage_results.append(StageResult(
        name="Aggregate", status="success",
        rows_in=rows_in_agg, rows_out=len(gold), rows_dropped=0,
        duration_ms=int((time.time() - t0) * 1000),
    ))

    total_ms = int((time.time() - t_total_start) * 1000)
    overall = "failed" if any(s.status == "failed" for s in stage_results) \
              else "warning" if any(s.status == "warning" for s in stage_results) \
              else "success"

    rec = RunRecord(run_id, timestamp, source_files,
                    rows_out_transform, 0.0, total_ms, overall, stage_results)

    return silver_df, stage_results, rec


def render_pipeline_bar(stage_results: List[StageResult], config_version: str = "2.1"):
    """Render pipeline stage status bar with colored pill cards."""
    if not stage_results:
        return

    cfg_status = {
        "success": ("#ECFDF5", "#059669", "#D1FAE5", "#059669", "OK"),
        "warning": ("#FFFBEB", "#D97706", "#FDE68A", "#F59E0B", "WARN"),
        "failed":  ("#FEF2F2", "#DC2626", "#FECACA", "#DC2626", "ERR"),
        "skipped": ("#F8FAFC", "#94A3B8", "#E2E8F0", "#CBD5E1", "SKIP"),
    }
    stage_abbr = {"Ingest": "IN", "Validate": "VAL", "Transform": "TRX", "Aggregate": "AGG"}

    stages_html = ""
    for i, s in enumerate(stage_results):
        bg, text, border, dot, lbl = cfg_status.get(s.status, cfg_status["skipped"])
        abbr = stage_abbr.get(s.name, s.name[:3].upper())
        drop = ("&minus;" + str(s.rows_dropped) + " dropped") if s.rows_dropped > 0 else ""
        drop_html = ('<div style="font-size:10px;color:#DC2626;font-weight:600;margin-top:2px;">' + drop + '</div>') if drop else ""

        arrow = ""
        if i < len(stage_results) - 1:
            arrow = (
                '<div style="display:flex;align-items:center;padding:0 4px;">'
                '<div style="color:#CBD5E1;font-size:20px;font-weight:300;line-height:1;">&rarr;</div>'
                '</div>'
            )

        stages_html += (
            '<div style="background:' + bg + ';border:1.5px solid ' + border + ';border-radius:12px;'
            'padding:12px 16px;min-width:110px;flex:1;">'
            '<div style="display:flex;align-items:center;gap:6px;margin-bottom:6px;">'
            '<div style="width:8px;height:8px;border-radius:50%;background:' + dot + ';flex-shrink:0;"></div>'
            '<span style="font-size:10px;font-weight:800;letter-spacing:1px;color:' + text + ';">'
            + abbr + ' &bull; ' + lbl + '</span>'
            + '</div>'
            + '<div style="font-size:12px;font-weight:700;color:#0F172A;">' + s.name + '</div>'
            + '<div style="font-size:11px;color:#64748B;margin-top:2px;">'
            + '{:,}'.format(s.rows_out) + ' rows &middot; ' + str(s.duration_ms) + 'ms'
            + '</div>'
            + drop_html
            + '</div>'
            + arrow
        )

    ts = datetime.now().strftime("%H:%M")
    header = (
        '<div style="font-size:10px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;'
        + 'color:#94A3B8;margin-bottom:10px;">'
        + 'Pipeline Status &nbsp;&bull;&nbsp; Config v' + config_version + ' &nbsp;&bull;&nbsp; Last run: ' + ts
        + '</div>'
    )

    html = (
        '<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:14px;'
        'padding:16px 20px;margin-bottom:14px;">'
        + header +
        '<div style="display:flex;gap:6px;align-items:stretch;flex-wrap:wrap;">'
        + stages_html +
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_run_history():
    """Render the run history table in an expander."""
    history = st.session_state.get("run_history", [])
    if not history:
        st.info("No pipeline runs recorded yet.")
        return
    rows = []
    for r in reversed(history[-50:]):
        rows.append({
            "Run ID"  : r.run_id,
            "Time"    : r.timestamp,
            "Files"   : ", ".join(r.source_files),
            "Rows"    : r.total_rows,
            "DQ Score": f"{r.dq_score:.1f}%",
            "Duration": f"{r.duration_ms}ms",
            "Status"  : r.status.upper(),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, height=280)


# ====================== PHASE 3: PIPELINE CONFIG ======================

PIPELINE_CONFIG = {
    "version"                  : "2.1",
    "last_modified"            : "2026-05-20",
    "ingestion_skip_rows"      : 8,
    "completeness_warn_pct"    : 5,
    "completeness_fail_pct"    : 20,
    "consistency_tolerance_pct": 1.0,
    "anomaly_sigma"            : 3.0,
    "duplicate_action"         : "warn",
    "concentration_warn_pct"   : 45,
    "concentration_fail_pct"   : 65,
    "repeat_rate_warn_pct"     : 35,
}

def get_config():
    """Return active config, merging defaults with any session-state overrides."""
    cfg = PIPELINE_CONFIG.copy()
    cfg.update(st.session_state.get("config_overrides", {}))
    return cfg


# ====================== PHASE 4: ALERT ENGINE ======================

@dataclass
class AlertRecord:
    alert_id  : str
    name      : str
    severity  : Literal["critical", "warning", "info"]
    message   : str
    timestamp : str
    acknowledged: bool = False


def evaluate_alerts(df: pd.DataFrame, cfg: dict) -> List[AlertRecord]:
    """Run alert rules against the current dataframe and return fired alerts."""
    alerts = []
    if df.empty:
        return alerts

    total_rev  = df["Amount"].sum()
    n_customers = df["Customer"].nunique()

    # Rule 1: Revenue Concentration
    if total_rev > 0:
        top5_pct = df.groupby("Customer")["Amount"].sum().nlargest(5).sum() / total_rev * 100
        if top5_pct > cfg["concentration_fail_pct"]:
            alerts.append(AlertRecord(
                alert_id="conc_critical", name="Revenue Concentration",
                severity="critical",
                message=f"Top-5 customers = {top5_pct:.1f}% of revenue (threshold: {cfg['concentration_fail_pct']}%)",
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"),
            ))
        elif top5_pct > cfg["concentration_warn_pct"]:
            alerts.append(AlertRecord(
                alert_id="conc_warn", name="Revenue Concentration",
                severity="warning",
                message=f"Top-5 customers = {top5_pct:.1f}% of revenue (threshold: {cfg['concentration_warn_pct']}%)",
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"),
            ))

    # Rule 2: Low Repeat Rate
    if n_customers > 0:
        repeat_n = (df.groupby("Customer")["Voucher_No"].nunique() > 1).sum()
        repeat_rate = repeat_n / n_customers * 100
        if repeat_rate < cfg["repeat_rate_warn_pct"]:
            alerts.append(AlertRecord(
                alert_id="repeat_low", name="Low Repeat Purchase Rate",
                severity="warning",
                message=f"Repeat rate {repeat_rate:.0f}% — below {cfg['repeat_rate_warn_pct']}% threshold. Churn risk.",
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"),
            ))

    # Rule 3: Zero-invoice month gap
    if "Date" in df.columns and df["Date"].notna().any():
        monthly = (df.dropna(subset=["Date"])
                   .groupby(df.dropna(subset=["Date"])["Date"].dt.to_period("M"))["Amount"]
                   .sum())
        if len(monthly) >= 2:
            zero_months = monthly[monthly == 0]
            if not zero_months.empty:
                alerts.append(AlertRecord(
                    alert_id="zero_month", name="Revenue Gap Detected",
                    severity="warning",
                    message=f"{len(zero_months)} month(s) show zero invoices: {', '.join(str(m) for m in zero_months.index)}",
                    timestamp=datetime.now().strftime("%Y-%m-%d %H:%M"),
                ))

    return alerts


def render_alerts_tab(alerts: List[AlertRecord]):
    """Render the Alerts tab content."""
    acked = st.session_state.get("acked_alerts", set())
    active = [a for a in alerts if a.alert_id not in acked]
    resolved = [a for a in alerts if a.alert_id in acked]

    sev_color  = {"critical": "#DC2626", "warning": "#D97706", "info": "#3B82F6"}
    sev_bg     = {"critical": "#FEF2F2", "warning": "#FFFBEB", "info": "#EFF6FF"}
    sev_label  = {"critical": "CRITICAL", "warning": "WARNING",  "info": "INFO"}

    if not active:
        st.markdown("""
        <div style="background:#ECFDF5;border:1.5px solid #059669;border-radius:12px;
                    padding:28px;text-align:center;margin-top:16px;">
            <div style="font-size:18px;font-weight:800;color:#059669;">No Active Alerts</div>
            <div style="font-size:13px;color:#065F46;margin-top:6px;">
                All alert rules passed. Pipeline is healthy.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"#### Active Alerts ({len(active)})")
        for a in active:
            col  = sev_color.get(a.severity, "#64748B")
            bg   = sev_bg.get(a.severity, "#F8FAFC")
            lbl  = sev_label.get(a.severity, "INFO")
            st.markdown(f"""
            <div style="background:{bg};border-left:5px solid {col};border-radius:10px;
                        padding:16px 20px;margin-bottom:10px;">
                <div style="display:flex;align-items:center;gap:12px;">
                    <span style="background:{col};color:#fff;font-size:11px;font-weight:800;
                                 padding:3px 10px;border-radius:20px;">{lbl}</span>
                    <span style="font-weight:700;color:#0F172A;font-size:13px;">{a.name}</span>
                    <span style="margin-left:auto;font-size:11px;color:#94A3B8;">{a.timestamp}</span>
                </div>
                <div style="font-size:13px;color:#475569;margin-top:8px;">{a.message}</div>
            </div>
            """, unsafe_allow_html=True)
            if st.button(f"Acknowledge", key=f"ack_{a.alert_id}"):
                if "acked_alerts" not in st.session_state:
                    st.session_state["acked_alerts"] = set()
                st.session_state["acked_alerts"].add(a.alert_id)
                st.rerun()

    if resolved:
        with st.expander(f"Resolved / Acknowledged ({len(resolved)})"):
            for a in resolved:
                st.markdown(f"~~{a.name}~~ — {a.message}")


# ====================== PREDICTION ENGINE ======================

def _safe_div(a, b, default=0.0):
    return a / b if b else default


def predict_next_month_revenue(df: pd.DataFrame):
    """
    Weighted linear regression on monthly revenue.
    Returns (forecast, lower_ci, upper_ci, monthly_df, slope_pct).
    """
    if "Date" not in df.columns or df["Date"].dropna().empty:
        return None, None, None, None, None

    dated = df.dropna(subset=["Date"]).copy()
    dated["_month"] = dated["Date"].dt.to_period("M")
    monthly = dated.groupby("_month")["Amount"].sum().reset_index()
    monthly.columns = ["Month", "Revenue"]
    monthly["t"] = range(len(monthly))

    if len(monthly) < 3:
        return None, None, None, monthly, None

    t = monthly["t"].values.astype(float)
    y = monthly["Revenue"].values.astype(float)

    # Weighted: recent months get higher weight
    w = np.exp(0.3 * (t - t[-1]))
    w /= w.sum()

    # Weighted least squares
    W = np.diag(w)
    X = np.column_stack([np.ones_like(t), t])
    try:
        beta = np.linalg.lstsq(X.T @ W @ X, X.T @ W @ y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None, None, None, monthly, None

    intercept, slope = beta
    t_next = t[-1] + 1
    forecast = intercept + slope * t_next

    # Residual std for CI
    y_hat = intercept + slope * t
    resid = y - y_hat
    std_err = np.std(resid) * 1.96  # 95% CI

    lower = max(0, forecast - std_err)
    upper = forecast + std_err

    slope_pct = _safe_div(slope, y.mean()) * 100

    # Append forecast row
    next_label = (monthly["Month"].iloc[-1] + 1).strftime("%Y-%m")
    forecast_row = pd.DataFrame({
        "Month": [next_label], "Revenue": [forecast], "t": [t_next], "_forecast": [True]
    })
    monthly["_forecast"] = False
    monthly_ext = pd.concat([monthly, forecast_row], ignore_index=True)

    return forecast, lower, upper, monthly_ext, slope_pct


def predict_churn_risk(df: pd.DataFrame):
    """
    RFM-based churn risk per customer.
    Returns DataFrame with columns: Customer, Last_Order, Avg_Gap_Days,
    Days_Since, Orders, Revenue, Churn_Score (0-100), Risk_Label.
    """
    if "Date" not in df.columns or df["Date"].dropna().empty:
        return pd.DataFrame()

    dated = df.dropna(subset=["Date", "Customer"]).copy()
    ref_date = dated["Date"].max()

    agg = dated.groupby("Customer").agg(
        Last_Order=("Date", "max"),
        First_Order=("Date", "min"),
        Orders=("Voucher_No", "nunique"),
        Revenue=("Amount", "sum"),
    ).reset_index()

    agg["Days_Since"] = (ref_date - agg["Last_Order"]).dt.days
    agg["Tenure_Days"] = (agg["Last_Order"] - agg["First_Order"]).dt.days.clip(lower=1)
    agg["Avg_Gap_Days"] = (agg["Tenure_Days"] / agg["Orders"].clip(lower=1)).round(0)

    # Churn score: 0 = loyal, 100 = gone
    # Components: recency (50%), frequency (30%), revenue (20%)
    max_days = agg["Days_Since"].max() or 1
    max_gap  = agg["Avg_Gap_Days"].max() or 1
    max_rev  = agg["Revenue"].max() or 1

    recency_score  = (agg["Days_Since"] / max_days) * 50
    freq_score     = (1 - (agg["Orders"].clip(upper=20) / 20)) * 30
    rev_score      = (1 - (agg["Revenue"] / max_rev)) * 20

    agg["Churn_Score"] = (recency_score + freq_score + rev_score).clip(0, 100).round(1)

    def label(s):
        if s >= 70: return "High Risk"
        if s >= 40: return "Medium Risk"
        return "Loyal"

    agg["Risk_Label"] = agg["Churn_Score"].apply(label)
    agg["Last_Order"] = agg["Last_Order"].dt.strftime("%d-%b-%Y")

    return agg[["Customer", "Last_Order", "Avg_Gap_Days", "Days_Since",
                "Orders", "Revenue", "Churn_Score", "Risk_Label"]].sort_values(
        "Churn_Score", ascending=False
    )


def predict_reorder_dates(df: pd.DataFrame, top_n: int = 10):
    """
    For each top customer, predict next expected reorder date
    based on their average inter-order gap.
    Returns DataFrame with: Customer, Last_Order, Avg_Gap_Days,
    Predicted_Next, Days_Until, Status.
    """
    if "Date" not in df.columns or df["Date"].dropna().empty:
        return pd.DataFrame()

    dated = df.dropna(subset=["Date", "Customer"]).copy()
    ref_date = dated["Date"].max()

    top_custs = dated.groupby("Customer")["Amount"].sum().nlargest(top_n).index
    dated = dated[dated["Customer"].isin(top_custs)]

    rows = []
    for cust, grp in dated.groupby("Customer"):
        order_dates = grp["Date"].drop_duplicates().sort_values().values
        if len(order_dates) < 2:
            continue
        gaps = np.diff(order_dates).astype("timedelta64[D]").astype(int)
        avg_gap = int(np.median(gaps))
        last_order = pd.Timestamp(order_dates[-1])
        predicted = last_order + pd.Timedelta(days=avg_gap)
        days_until = (predicted - ref_date).days
        revenue = grp["Amount"].sum()

        if days_until < -14:
            status = "Overdue"
        elif days_until < 0:
            status = "Due Now"
        elif days_until <= 14:
            status = "Due Soon"
        else:
            status = "On Track"

        rows.append({
            "Customer"     : cust,
            "Revenue"      : revenue,
            "Last_Order"   : last_order.strftime("%d-%b-%Y"),
            "Avg_Gap_Days" : avg_gap,
            "Predicted_Next": predicted.strftime("%d-%b-%Y"),
            "Days_Until"   : days_until,
            "Status"       : status,
        })

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values("Days_Until")


def predict_item_trends(df: pd.DataFrame, top_n: int = 10):
    """
    For each top item, compute monthly revenue slope.
    Returns DataFrame: Item, Avg_Monthly_Rev, Trend_Pct, Direction, Last_3M_Rev.
    """
    if "Date" not in df.columns or df["Date"].dropna().empty:
        return pd.DataFrame()

    dated = df.dropna(subset=["Date", "Item"]).copy()
    dated["_month"] = dated["Date"].dt.to_period("M")

    top_items = dated.groupby("Item")["Amount"].sum().nlargest(top_n).index
    dated = dated[dated["Item"].isin(top_items)]

    rows = []
    for item, grp in dated.groupby("Item"):
        monthly = grp.groupby("_month")["Amount"].sum().reset_index()
        monthly["t"] = range(len(monthly))
        if len(monthly) < 2:
            continue
        t = monthly["t"].values.astype(float)
        y = monthly["Amount"].values.astype(float)
        slope = np.polyfit(t, y, 1)[0] if len(t) >= 2 else 0
        avg_rev = y.mean()
        trend_pct = _safe_div(slope, avg_rev) * 100
        last3 = y[-3:].sum() if len(y) >= 3 else y.sum()
        direction = "Growing" if trend_pct > 5 else ("Declining" if trend_pct < -5 else "Stable")
        rows.append({
            "Item"          : item,
            "Avg_Monthly_Rev": avg_rev,
            "Trend_Pct"     : round(trend_pct, 1),
            "Direction"     : direction,
            "Last_3M_Rev"   : last3,
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Trend_Pct", ascending=False)


def predict_revenue_target(df: pd.DataFrame, target: float):
    """
    Projects whether the current month will hit the given target.
    Uses days-elapsed rate to extrapolate full-month revenue.
    Returns dict with keys:
      month_str, earned_so_far, projected_full, target, gap,
      pct_of_target, days_elapsed, days_total, days_remaining,
      daily_rate_needed, daily_rate_actual, on_track (bool),
      status_label, status_color, fill_pct, projection_pct.
    """
    if "Date" not in df.columns or df["Date"].dropna().empty or target <= 0:
        return None

    dated = df.dropna(subset=["Date"]).copy()
    now   = dated["Date"].max()

    # Current month data
    cur_month = now.to_period("M")
    cur_data  = dated[dated["Date"].dt.to_period("M") == cur_month]
    earned    = cur_data["Amount"].sum()

    # Calendar arithmetic
    month_start   = cur_month.to_timestamp()
    month_end     = (cur_month + 1).to_timestamp() - pd.Timedelta(days=1)
    days_total    = (month_end - month_start).days + 1
    days_elapsed  = (now - month_start).days + 1
    days_remaining = max(days_total - days_elapsed, 0)

    daily_rate_actual = earned / days_elapsed if days_elapsed > 0 else 0
    projected_full    = daily_rate_actual * days_total
    daily_rate_needed = max(target - earned, 0) / days_remaining if days_remaining > 0 else 0

    gap       = target - projected_full
    pct_proj  = min(projected_full / target * 100, 150)   # cap display at 150%
    fill_pct  = min(earned / target * 100, 100)
    on_track  = projected_full >= target * 0.95            # within 5% counts

    if on_track:
        status_label, status_color = "ON TRACK", "#059669"
    elif pct_proj >= 75:
        status_label, status_color = "AT RISK",  "#D97706"
    else:
        status_label, status_color = "OFF TRACK", "#DC2626"

    return dict(
        month_str        = cur_month.strftime("%B %Y"),
        earned_so_far    = earned,
        projected_full   = projected_full,
        target           = target,
        gap              = gap,
        pct_of_target    = pct_proj,
        days_elapsed     = days_elapsed,
        days_total       = days_total,
        days_remaining   = days_remaining,
        daily_rate_actual= daily_rate_actual,
        daily_rate_needed= daily_rate_needed,
        on_track         = on_track,
        status_label     = status_label,
        status_color     = status_color,
        fill_pct         = fill_pct,
        projection_pct   = pct_proj,
    )


def render_prediction_card(title, value, subtitle, color, icon):
    """Render a single KPI-style prediction card."""
    html = (
        '<div style="background:#FFFFFF;border:1.5px solid ' + color + '33;border-radius:14px;'
        'padding:16px 20px;box-shadow:0 2px 10px rgba(0,0,0,0.06);height:100%;">'
        '<div style="font-size:11px;font-weight:700;letter-spacing:1px;text-transform:uppercase;'
        'color:#94A3B8;margin-bottom:8px;">' + icon + '  ' + title + '</div>'
        '<div style="font-size:26px;font-weight:800;color:' + color + ';line-height:1.1;">' + value + '</div>'
        '<div style="font-size:11px;color:#64748B;margin-top:6px;">' + subtitle + '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# ====================== INSIGHTS ENGINE ======================
def generate_insights(df_f):
    insights = []
    if df_f.empty:
        return insights

    total_rev   = df_f['Amount'].sum()
    n_customers = df_f['Customer'].nunique()
    n_orders    = df_f['Voucher_No'].nunique()

    cust_rev = df_f.groupby('Customer')['Amount'].sum().sort_values(ascending=False)
    top5_pct = cust_rev.head(5).sum() / total_rev * 100 if total_rev > 0 else 0
    top3_names = ', '.join(cust_rev.head(3).index.tolist())

    if top5_pct > 65:
        insights.append(dict(
            type  = 'critical',
            title = f'⚠️ Revenue Concentration Risk — Top 5 Customers = {top5_pct:.1f}%',
            body  = f'Your top 3 customers ({top3_names}) account for a disproportionate share of revenue.',
            followups = [
                f'Schedule quarterly review with {cust_rev.index[0]}',
                'Identify 3 new prospects in same segment',
                'Create Key Account retention plan',
            ]
        ))
    elif top5_pct > 45:
        insights.append(dict(
            type  = 'warning',
            title = f'🟡 Moderate Concentration — Top 5 = {top5_pct:.1f}%',
            body  = f'Top 3: {top3_names}.',
            followups = ['Add 2 new customers per month']
        ))

    if df_f['Date'].notna().any():
        df_dated = df_f.dropna(subset=['Date']).copy()
        df_dated['_month'] = df_dated['Date'].dt.to_period('M')
        monthly = df_dated.groupby('_month')['Amount'].sum()

        if len(monthly) >= 2:
            last_m  = monthly.index[-1]
            prev_m  = monthly.index[-2]
            last_v  = monthly.iloc[-1]
            prev_v  = monthly.iloc[-2]
            mom     = (last_v - prev_v) / prev_v * 100 if prev_v > 0 else 0

            if mom >= 15:
                insights.append(dict(
                    type  = 'positive',
                    title = f'🚀 Strong Growth — Revenue Up {mom:+.1f}% MoM',
                    body  = f'{fmt_inr(last_v)} in {last_m} vs {fmt_inr(prev_v)} prior.',
                    followups = ['Identify growth drivers', 'Lock in repeat orders']
                ))
            elif mom <= -15:
                insights.append(dict(
                    type  = 'critical',
                    title = f'📉 Revenue Declined {mom:.1f}% MoM',
                    body  = f'Dropped from {fmt_inr(prev_v)} to {fmt_inr(last_v)}.',
                    followups = ['Check non-reordering customers', 'Call top 5 clients']
                ))

    repeat_cust = df_f.groupby('Customer')['Voucher_No'].nunique()
    repeat_n    = (repeat_cust > 1).sum()
    repeat_rate = repeat_n / n_customers * 100 if n_customers > 0 else 0

    if repeat_rate >= 60:
        insights.append(dict(
            type  = 'positive',
            title = f'✅ Strong Loyalty — {repeat_rate:.0f}% Repeat Rate',
            body  = f'{repeat_n} of {n_customers} customers reordered.',
            followups = ['Send thank-you to top repeaters']
        ))
    elif repeat_rate < 35:
        insights.append(dict(
            type  = 'warning',
            title = f'🔄 Low Repeat — {repeat_rate:.0f}%',
            body  = 'High churn risk.',
            followups = ['Call one-time buyers from last 60 days']
        ))

    item_rev  = df_f.groupby('Item')['Amount'].sum().sort_values(ascending=False)
    top3_items = item_rev.head(3)
    top3_share = top3_items.sum() / total_rev * 100 if total_rev > 0 else 0

    insights.append(dict(
        type  = 'info',
        title = f'📦 Star Products — {top3_share:.0f}% of Revenue',
        body  = ', '.join([f"{k}: {fmt_inr(v)}" for k, v in top3_items.items()]),
        followups = ['Ensure raw material stock for top items']
    ))

    if 'Reference_Type' in df_f.columns:
        fallback_pct = (df_f['Reference_Type'] == 'Narration (fallback)').mean() * 100
        if fallback_pct > 25:
            insights.append(dict(
                type  = 'warning',
                title = f'📋 {fallback_pct:.0f}% Missing Order Numbers',
                body  = 'Many invoices use Narration instead of PO numbers.',
                followups = ['Audit and add proper references in Tally']
            ))

    avg_ov = total_rev / n_orders if n_orders > 0 else 0
    insights.append(dict(
        type  = 'info',
        title = f'💰 Average Order: {fmt_inr(avg_ov)}',
        body  = f'{n_orders} invoices across {n_customers} customers.',
        followups = ['Identify low-AOV customers for upsell']
    ))

    return insights


def render_insight_card(ins):
    color_map = {
        'critical': ('#DC2626', '#FEF2F2'),
        'warning':  ('#F59E0B', '#FFFBEB'),
        'positive': ('#10B981', '#ECFDF5'),
        'info':     ('#3B82F6', '#EFF6FF'),
    }
    border, bg = color_map.get(ins['type'], ('#94A5A6', '#F8F9FA'))

    card_style  = f"background:{bg};border-left:5px solid {border};border-radius:10px;padding:18px 22px;margin-bottom:14px;box-shadow:0 2px 6px rgba(0,0,0,0.06);"
    title_style = f"color:{border};font-size:14px;font-weight:700;margin-bottom:8px;line-height:1.4;"
    body_style  = "color:#475569;font-size:13px;line-height:1.6;margin-bottom:10px;"

    followup_html = ""
    if ins.get("followups"):
        items = ''.join([f'<div style="padding:4px 0;color:#64748B;font-size:12px;">→ {f}</div>' 
                        for f in ins["followups"]])
        followup_html = f'<div style="border-top:1px solid rgba(0,0,0,0.08);margin-top:12px;padding-top:10px;"><strong style="font-size:11px;text-transform:uppercase;color:#64748B;">Actions:</strong>{items}</div>'

    st.markdown(
        f'<div style="{card_style}"><div style="{title_style}">{ins["title"]}</div>' +
        f'<div style="{body_style}">{ins["body"]}</div>{followup_html}</div>',
        unsafe_allow_html=True,
    )


# ── Industry Mapper ──
INDUSTRY_KEYWORDS = {
    "Sugar / Distillery": ["sugar", "distillery", "chini", "shakkar", "ethanol", "molasses"],
    "Power / Energy": ["power", "energy", "hpcl", "bpcl", "iocl", "ongc", "ntpc", "adani"],
    "Biofuel / Biogas": ["biofuel", "biogas", "bio", "visag"],
    "Chemical / Pharma": ["chemical", "pharma", "chem", "lab", "polymer"],
    "Valve / OEM": ["valve", "advance valve", "sanket", "kirloskar"],
    "Defence / Government": ["army", "navy", "defence", "ordnance", "HAL", "DRDO"],
    "Fertiliser / Agro": ["fertiliser", "fertilizer", "agro", "iffco", "NFL"],
    "Paper / Textile": ["paper", "textile", "fabric", "mill"],
    "Puri Industries": ["puri"],
}

def assign_industry(customer_name):
    name_lower = str(customer_name).lower()
    for industry, keywords in INDUSTRY_KEYWORDS.items():
        if any(kw.lower() in name_lower for kw in keywords):
            return industry
    return "Other / Miscellaneous"



# ====================== APP TOUR + SPOTLIGHT ENGINE ======================

TOUR_STEPS = [
    {
        "step": 1,
        "title": "Upload Your Tally CSV",
        "icon": "📁",
        "target": "Sidebar → Data Upload",
        "body": (
            "Start by uploading one or more Tally Sales Register CSV exports. "
            "The pipeline auto-detects columns, parses rate formats like 630.00/Nos, "
            "and handles multi-unit batches. Set Skip Header Rows = 8 for standard Tally exports."
        ),
        "tip": "You can upload Unit 1 and Unit 2 CSVs together — they merge automatically.",
        "color": "#6366F1",
    },
    {
        "step": 2,
        "title": "Read the System Header",
        "icon": "🖥️",
        "target": "Top dark banner",
        "body": (
            "The dark header bar shows your pipeline health at a glance: "
            "DQ Score (data quality %), number of quarantined rows, active alerts, and last run time. "
            "Green = healthy, amber = warnings, red = issues needing attention."
        ),
        "tip": "The MD VIEW badge confirms you are seeing the executive-level view.",
        "color": "#0EA5E9",
    },
    {
        "step": 3,
        "title": "Pipeline Status Bar",
        "icon": "⚙️",
        "target": "Below header — 4 stage cards",
        "body": (
            "Four colored cards show each stage of your data pipeline: "
            "IN (Ingest) → VAL (Validate) → TRX (Transform) → AGG (Aggregate). "
            "Each card shows row counts and processing time. "
            "Green = success, amber = warnings, red = failed."
        ),
        "tip": "TRX dropped rows are raw header/footer lines from Tally — not real data loss.",
        "color": "#059669",
    },
    {
        "step": 4,
        "title": "Data Quality Score",
        "icon": "✅",
        "target": "DQ banner with ring + 5 check cards",
        "body": (
            "Five automated checks run on every upload: Completeness, Consistency "
            "(Qty × Rate = Amount), Anomaly Detection (3-sigma outliers), "
            "Duplicate Invoices, and Date Continuity. "
            "Each card shows Pass / Warn / Fail with the metric value."
        ),
        "tip": "Click the Quarantine tab to see exactly which rows failed and why.",
        "color": "#D97706",
    },
    {
        "step": 5,
        "title": "Filters — Customer & Order Search",
        "icon": "🔍",
        "target": "Filter bar below DQ banner",
        "body": (
            "Use the Customer dropdown to select one or more customers — type to filter the list. "
            "Use the Order / Narration dropdown to find specific PO numbers or narration text. "
            "All charts and KPIs update instantly when filters change."
        ),
        "tip": "Select multiple customers to compare their revenue side by side.",
        "color": "#8B5CF6",
    },
    {
        "step": 6,
        "title": "KPI Row",
        "icon": "📊",
        "target": "5 metric cards below filters",
        "body": (
            "Five key numbers: Total Revenue, Invoice Count, Average Invoice Value, "
            "Active Customers, and Top-5 Concentration. "
            "Concentration above 60% triggers a warning — high dependence on few customers is a risk."
        ),
        "tip": "Hover over any metric card to see it lift — all values respond to your active filters.",
        "color": "#DC2626",
    },
    {
        "step": 7,
        "title": "Trends Tab",
        "icon": "📈",
        "target": "First tab",
        "body": (
            "Monthly revenue bar chart, revenue by unit donut, weekly trend line, "
            "and weekday heatmap showing which days generate the most revenue. "
            "Use the Source Lineage expander to trace exactly where each chart's data came from."
        ),
        "tip": "Switch to Dark chart theme in the sidebar for boardroom presentations.",
        "color": "#6366F1",
    },
    {
        "step": 8,
        "title": "Customers Tab",
        "icon": "👥",
        "target": "Second tab",
        "body": (
            "Three views: Revenue Ranking (bar chart of top N customers), "
            "Pareto 80/20 analysis (see which customers make up 80% of revenue), "
            "and Monthly Trend by Customer (top 5 customers over time)."
        ),
        "tip": "The Pareto view is the most important — if 3 customers = 80%, that is a critical risk.",
        "color": "#0EA5E9",
    },
    {
        "step": 9,
        "title": "Insights Tab",
        "icon": "🔥",
        "target": "Fifth tab",
        "body": (
            "Auto-generated MD-level insights: concentration risk, MoM growth/decline, "
            "loyalty rate, star products, and missing PO numbers. "
            "Each card includes action items you can act on immediately."
        ),
        "tip": "Critical (red) cards need action this week. Warning (amber) cards need monitoring.",
        "color": "#F59E0B",
    },
    {
        "step": 10,
        "title": "Predictions Tab",
        "icon": "🔮",
        "target": "Last tab — Predictions",
        "body": (
            "Five AI-powered modules: Revenue Forecast (next month projection with confidence band), "
            "Churn Risk Map (RFM scoring per customer), Reorder Predictions (which customers are overdue), "
            "Product Demand Trends (growing vs declining items), "
            "and Revenue Target Tracker (are you on pace to hit your monthly target?)."
        ),
        "tip": "Set your monthly target in Section 5 — the gauge updates in real time.",
        "color": "#8B5CF6",
    },
]


def render_tour_step(step_dict):
    """Render one tour step card."""
    c = step_dict["color"]
    html = (
        '<div style="background:#FFFFFF;border:2px solid ' + c + ';border-radius:14px;'
        'padding:20px 24px;margin-bottom:12px;box-shadow:0 4px 16px ' + c + '22;">'
        '<div style="display:flex;align-items:center;gap:12px;margin-bottom:12px;">'
        '<div style="background:' + c + ';color:#fff;font-size:13px;font-weight:800;'
        'width:32px;height:32px;border-radius:50%;display:flex;align-items:center;'
        'justify-content:center;flex-shrink:0;">' + str(step_dict["step"]) + '</div>'
        '<div>'
        '<div style="font-size:10px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;'
        'color:#94A3B8;">' + step_dict["icon"] + '  ' + step_dict["target"] + '</div>'
        '<div style="font-size:16px;font-weight:800;color:#0F172A;">' + step_dict["title"] + '</div>'
        '</div>'
        '</div>'
        '<div style="font-size:13px;color:#475569;line-height:1.7;margin-bottom:12px;">'
        + step_dict["body"] +
        '</div>'
        '<div style="background:' + c + '11;border-left:3px solid ' + c + ';border-radius:4px;'
        'padding:8px 14px;font-size:12px;color:' + c + ';font-weight:600;">'
        '💡 ' + step_dict["tip"] +
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_spotlight(title, body, tip=None, color="#6366F1", icon="ℹ️"):
    """Render a contextual spotlight tooltip expander."""
    label = icon + "  What is this? — " + title
    with st.expander(label, expanded=False):
        st.markdown(
            '<div style="font-size:13px;color:#475569;line-height:1.7;">' + body + '</div>',
            unsafe_allow_html=True
        )
        if tip:
            st.markdown(
                '<div style="background:' + color + '11;border-left:3px solid ' + color + ';'
                'border-radius:4px;padding:8px 14px;font-size:12px;color:' + color + ';'
                'font-weight:600;margin-top:8px;">💡 ' + tip + '</div>',
                unsafe_allow_html=True
            )


def build_user_guide_html():
    """Generate a complete, self-contained HTML user guide document."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Mangla Sales Intelligence — User Guide</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', Arial, sans-serif; color: #1E293B;
         background: #F8FAFC; line-height: 1.7; }
  .cover { background: linear-gradient(135deg, #0A1628 0%, #1E3A5F 100%);
            color: #fff; padding: 60px 48px 48px; }
  .cover-tag { font-size: 11px; font-weight: 700; letter-spacing: 3px;
               text-transform: uppercase; color: #3B6FA0; margin-bottom: 12px; }
  .cover-title { font-size: 36px; font-weight: 800; letter-spacing: -1px;
                 margin-bottom: 8px; }
  .cover-sub { font-size: 16px; color: #94A3B8; margin-bottom: 32px; }
  .cover-meta { display: flex; gap: 32px; flex-wrap: wrap; }
  .cover-meta div { font-size: 12px; color: #64748B; }
  .cover-meta strong { display: block; font-size: 14px; color: #CBD5E1; }
  .toc { background: #FFFFFF; padding: 40px 48px; border-bottom: 1px solid #E2E8F0; }
  .toc h2 { font-size: 14px; font-weight: 700; letter-spacing: 1px;
             text-transform: uppercase; color: #94A3B8; margin-bottom: 16px; }
  .toc ol { padding-left: 20px; }
  .toc li { margin-bottom: 6px; font-size: 14px; color: #475569; }
  .toc a { color: #6366F1; text-decoration: none; }
  .content { max-width: 900px; margin: 0 auto; padding: 48px 48px 80px; }
  h1 { font-size: 28px; font-weight: 800; color: #0F172A; margin: 48px 0 16px;
       padding-bottom: 8px; border-bottom: 2px solid #E2E8F0; }
  h2 { font-size: 20px; font-weight: 700; color: #1E293B; margin: 32px 0 12px; }
  h3 { font-size: 15px; font-weight: 700; color: #374151; margin: 20px 0 8px; }
  p { font-size: 14px; color: #475569; margin-bottom: 14px; }
  ul, ol { padding-left: 24px; margin-bottom: 14px; }
  li { font-size: 14px; color: #475569; margin-bottom: 6px; }
  .callout { border-radius: 10px; padding: 14px 18px; margin: 16px 0; font-size: 13px; }
  .callout.tip { background: #EFF6FF; border-left: 4px solid #6366F1; color: #1D4ED8; }
  .callout.warn { background: #FFFBEB; border-left: 4px solid #F59E0B; color: #92400E; }
  .callout.info { background: #ECFDF5; border-left: 4px solid #059669; color: #065F46; }
  .callout.danger { background: #FEF2F2; border-left: 4px solid #DC2626; color: #991B1B; }
  table { width: 100%; border-collapse: collapse; margin: 16px 0; font-size: 13px; }
  th { background: #F1F5F9; font-weight: 700; padding: 10px 14px;
       text-align: left; border: 1px solid #E2E8F0; color: #374151; }
  td { padding: 9px 14px; border: 1px solid #E2E8F0; color: #475569; }
  tr:nth-child(even) td { background: #F8FAFC; }
  .badge { display: inline-block; padding: 2px 10px; border-radius: 20px;
           font-size: 11px; font-weight: 700; }
  .badge.green { background: #ECFDF5; color: #059669; }
  .badge.amber { background: #FFFBEB; color: #D97706; }
  .badge.red   { background: #FEF2F2; color: #DC2626; }
  .badge.blue  { background: #EFF6FF; color: #6366F1; }
  code { background: #F1F5F9; border-radius: 4px; padding: 2px 6px;
         font-family: monospace; font-size: 12px; color: #0F172A; }
  .step-num { display: inline-flex; align-items: center; justify-content: center;
              width: 24px; height: 24px; border-radius: 50%; background: #6366F1;
              color: #fff; font-size: 12px; font-weight: 800; margin-right: 8px;
              flex-shrink: 0; }
  .step { display: flex; align-items: flex-start; gap: 8px; margin-bottom: 12px; }
  footer { text-align: center; font-size: 12px; color: #94A3B8;
           padding: 32px; background: #0F172A; color: #475569; margin-top: 40px; }
</style>
</head>
<body>

<div class="cover">
  <div class="cover-tag">User Documentation v2.0</div>
  <div class="cover-title">Mangla Sales Intelligence</div>
  <div class="cover-sub">Enterprise Pipeline Dashboard — MD Reference Guide</div>
  <div class="cover-meta">
    <div><strong>Document Version</strong>2.0 — May 2026</div>
    <div><strong>Audience</strong>MD, Senior Management</div>
    <div><strong>App Version</strong>app8.py (Pipeline v2.1)</div>
    <div><strong>Data Source</strong>Tally Sales Register CSV</div>
  </div>
</div>

<div class="toc">
  <h2>Table of Contents</h2>
  <ol>
    <li><a href="#getting-started">Getting Started — Upload &amp; First Run</a></li>
    <li><a href="#system-header">Reading the System Header</a></li>
    <li><a href="#pipeline">Understanding the Pipeline Stages</a></li>
    <li><a href="#dq">Data Quality Engine</a></li>
    <li><a href="#filters">Filters &amp; Search</a></li>
    <li><a href="#kpis">KPI Cards Reference</a></li>
    <li><a href="#tabs">Tab-by-Tab Guide</a></li>
    <li><a href="#predictions">Predictions Module</a></li>
    <li><a href="#alerts">Alerts &amp; Quarantine</a></li>
    <li><a href="#config">Pipeline Configuration</a></li>
    <li><a href="#faq">FAQ &amp; Troubleshooting</a></li>
  </ol>
</div>

<div class="content">

<h1 id="getting-started">1. Getting Started</h1>
<h2>Uploading Your Tally CSV</h2>
<p>Mangla Sales Intelligence reads the <strong>Tally Sales Register</strong> export format. To upload:</p>
<div class="step"><span class="step-num">1</span><span>Open the sidebar (left panel) and click <strong>Data Upload</strong>.</span></div>
<div class="step"><span class="step-num">2</span><span>Click <strong>Browse files</strong> and select one or more <code>.csv</code> files. You can upload Unit 1 and Unit 2 together — they are merged automatically.</span></div>
<div class="step"><span class="step-num">3</span><span>Set <strong>Skip Header Rows = 8</strong> (standard Tally Sales Register export). If your export has a different number of header rows, adjust accordingly.</span></div>
<div class="step"><span class="step-num">4</span><span>The pipeline runs instantly — no button press needed.</span></div>

<div class="callout tip">
  <strong>Tip:</strong> Tally rate columns like <code>630.00/Nos</code> or <code>1250.50/MT</code> are parsed automatically. The number and unit are separated and stored individually.
</div>

<h2>Supported CSV Format</h2>
<table>
  <tr><th>Column (Tally Name)</th><th>Detected As</th><th>Required?</th></tr>
  <tr><td>Date / Vch Date</td><td>Invoice date</td><td>Recommended</td></tr>
  <tr><td>Particulars / Account</td><td>Customer name</td><td>Yes</td></tr>
  <tr><td>Voucher No / Vch No</td><td>Invoice number</td><td>Recommended</td></tr>
  <tr><td>Gross / Amount / Value</td><td>Revenue amount</td><td>Yes</td></tr>
  <tr><td>Quantity / Qty</td><td>Units sold</td><td>Optional</td></tr>
  <tr><td>Rate</td><td>Unit price</td><td>Optional</td></tr>
  <tr><td>Order No / Ord No</td><td>Purchase order reference</td><td>Optional</td></tr>
  <tr><td>Narration</td><td>Free-text description</td><td>Optional</td></tr>
</table>

<h1 id="system-header">2. Reading the System Header</h1>
<p>The dark navy banner at the top shows your pipeline health at a glance:</p>
<table>
  <tr><th>Field</th><th>Meaning</th><th>Action if Red</th></tr>
  <tr><td>DQ Score</td><td>0–100% data quality composite score</td><td>Open Quarantine tab</td></tr>
  <tr><td>Quarantined</td><td>Rows that failed quality checks</td><td>Review in Quarantine tab</td></tr>
  <tr><td>Alerts</td><td>Active business rule violations</td><td>Open Alerts tab</td></tr>
  <tr><td>Last Run</td><td>Timestamp of most recent pipeline run</td><td>Re-upload if stale</td></tr>
</table>
<div class="callout info">DQ Score above 85% = <span class="badge green">PASS</span>. Between 50–85% = <span class="badge amber">WARN</span>. Below 50% = <span class="badge red">FAIL</span>. Aim for PASS before using data for decisions.</div>

<h1 id="pipeline">3. Pipeline Stages</h1>
<p>Every upload runs through four named stages automatically:</p>
<table>
  <tr><th>Stage</th><th>Abbrev</th><th>What It Does</th></tr>
  <tr><td>Ingest</td><td><code>IN</code></td><td>Reads raw CSV bytes, counts rows in the bronze layer</td></tr>
  <tr><td>Validate</td><td><code>VAL</code></td><td>Checks that expected columns exist (Date, Amount, Particulars)</td></tr>
  <tr><td>Transform</td><td><code>TRX</code></td><td>Parses rows, extracts items, rates, order numbers; dropped rows are Tally header/footer lines</td></tr>
  <tr><td>Aggregate</td><td><code>AGG</code></td><td>Builds gold-layer KPI tables (monthly revenue, customer revenue, etc.)</td></tr>
</table>
<div class="callout warn"><strong>TRX drops rows:</strong> It is normal for Transform to show fewer output rows than input. Tally CSVs contain header text, blank lines, and footer totals that are correctly removed during parsing.</div>

<h1 id="dq">4. Data Quality Engine</h1>
<p>Five automated checks run on every upload:</p>
<table>
  <tr><th>Check</th><th>What It Tests</th><th>Threshold</th></tr>
  <tr><td>Completeness</td><td>Null % in Date, Customer, Amount columns</td><td>Warn &gt;5%, Fail &gt;20%</td></tr>
  <tr><td>Consistency</td><td>Does Amount ≈ Quantity × Rate (within 1%)?</td><td>Warn if any mismatch</td></tr>
  <tr><td>Anomaly Detection</td><td>Amounts with z-score &gt; 3σ from mean</td><td>Configurable sigma (default 3.0)</td></tr>
  <tr><td>Duplicate Invoices</td><td>Voucher numbers appearing more than once</td><td>Warn if any duplicates</td></tr>
  <tr><td>Date Continuity</td><td>Gaps &gt; 7 days in the invoice date series</td><td>Info only</td></tr>
</table>
<div class="callout tip">Anomaly and Duplicate thresholds are configurable in the sidebar under <strong>Pipeline Config</strong>.</div>

<h1 id="filters">5. Filters &amp; Search</h1>
<h3>Customer Filter</h3>
<p>Click the <strong>Search Customer</strong> dropdown and type to narrow the list. Select one or more customers. All charts and KPIs update to show only that customer's data.</p>
<h3>Order / Narration Filter</h3>
<p>Click <strong>Search Order / Narration</strong> to select specific PO numbers or narration references. Useful for tracing a specific order or project.</p>
<h3>Date Range</h3>
<p>Drag or click the date range picker to restrict data to a specific period.</p>
<div class="callout tip">Combine all three filters. Example: Customer = "ADANI" + Date Range = "Jan–Mar 2026" shows only Adani invoices for Q1.</div>

<h1 id="kpis">6. KPI Cards Reference</h1>
<table>
  <tr><th>KPI</th><th>Formula</th><th>Watch Out For</th></tr>
  <tr><td>Total Revenue</td><td>Sum of all Amount values in filtered view</td><td>Should match Tally ledger totals</td></tr>
  <tr><td>Invoices</td><td>Count of unique Voucher Numbers</td><td>High count with low revenue = small orders</td></tr>
  <tr><td>Avg Invoice</td><td>Total Revenue / Invoice Count</td><td>Declining AOV = pricing pressure</td></tr>
  <tr><td>Active Customers</td><td>Count of unique Customer names</td><td>Fewer than last period = churn risk</td></tr>
  <tr><td>Top-5 Conc.</td><td>Top 5 customer revenue / Total revenue</td><td>Above 60% = concentration risk (red)</td></tr>
</table>

<h1 id="tabs">7. Tab-by-Tab Guide</h1>

<h2>📈 Trends</h2>
<p><strong>Monthly Revenue Bar Chart:</strong> Each bar is one month. Taller bars = more revenue. Use this to spot seasonal dips and growth months.</p>
<p><strong>Revenue by Unit Donut:</strong> Shows contribution of each uploaded unit (Unit 1, Unit 2, etc.).</p>
<p><strong>Weekly Trend Line:</strong> More granular than monthly — useful to spot which weeks stall.</p>
<p><strong>Weekday Heatmap:</strong> Darker cells = more revenue on that weekday in that month. If Fridays are always dark, customers prefer end-of-week ordering.</p>

<h2>👥 Customers</h2>
<p><strong>Revenue Ranking:</strong> Horizontal bar chart of top N customers by total revenue. Use the slider to show more or fewer.</p>
<p><strong>Pareto 80/20:</strong> Most important view. The red dotted line marks 80% cumulative revenue. If only 3 customers are left of that line, 80% of your revenue depends on 3 relationships.</p>
<p><strong>Monthly Trend by Customer:</strong> Tracks your top 5 customers month-by-month. Flat or falling lines for a top customer = early churn signal.</p>

<h2>📋 Orders</h2>
<p><strong>Order Value Distribution:</strong> Histogram of invoice values. A spike at low values means many small orders; a long right tail means a few very large ones.</p>
<p><strong>Orders by Customer:</strong> Bar chart coloured by invoice count — wide bars with many invoices = frequent buyers.</p>
<p><strong>Revenue by Industry:</strong> Auto-classifies customers by keyword matching into industries (Sugar, Power, Chemical, etc.). Pie + bar view. Customers tagged "Other" are shown in an expander — you can expand the keyword list in the config.</p>

<h2>📦 Items</h2>
<p><strong>Revenue Ranking:</strong> Which products earn the most.</p>
<p><strong>Qty Ranking:</strong> Which products sell the most units (volume ≠ revenue).</p>
<p><strong>Rate Distribution:</strong> Box plots showing rate variation per product. Wide boxes = inconsistent pricing.</p>
<p><strong>Customer × Item Heatmap:</strong> Which customers buy which products. Dark cells = high revenue combination. Use this to identify cross-sell opportunities.</p>

<h2>🔥 Insights</h2>
<p>Auto-generated MD-level alerts with action items. Cards are sorted by severity:</p>
<ul>
  <li><span class="badge red">Critical</span> — Requires immediate attention (concentration risk, revenue decline)</li>
  <li><span class="badge amber">Warning</span> — Monitor closely (moderate concentration, low repeat rate)</li>
  <li><span class="badge green">Positive</span> — Good signals (growth, high loyalty)</li>
  <li><span class="badge blue">Info</span> — Contextual facts (star products, average order value)</li>
</ul>
<p>Each card includes an <strong>Actions</strong> section with specific steps you can take this week.</p>

<h2>🗂 Raw Data</h2>
<p>Full transaction-level table with all parsed columns. Filter by unit, customer, or item. Download as CSV (filtered view or customer-item summary) using the download buttons at the bottom.</p>

<h1 id="predictions">8. Predictions Module</h1>
<div class="callout tip">All predictions use only pandas and numpy — no external ML dependencies. Minimum 2–3 months of data recommended for reliable forecasts.</div>

<h3>Section 1: Revenue Forecast</h3>
<p>Uses weighted linear regression on monthly totals. Recent months are weighted exponentially higher so old spikes don't distort the projection. The 95% confidence interval (whisker on the forecast bar) shows the realistic range.</p>
<div class="callout warn">Forecast accuracy degrades with fewer than 3 months of history. Always sanity-check against your pipeline knowledge.</div>

<h3>Section 2: Customer Churn Risk</h3>
<p>RFM (Recency, Frequency, Monetary) scoring per customer:</p>
<ul>
  <li><strong>Recency (50%):</strong> Days since last order — longer gaps = higher churn score</li>
  <li><strong>Frequency (30%):</strong> Number of unique orders — fewer orders = higher score</li>
  <li><strong>Revenue (20%):</strong> Lower-revenue customers churn more often</li>
</ul>
<table>
  <tr><th>Score Range</th><th>Label</th><th>Recommended Action</th></tr>
  <tr><td>70–100</td><td><span class="badge red">High Risk</span></td><td>Call this week — offer incentive or check relationship</td></tr>
  <tr><td>40–69</td><td><span class="badge amber">Medium Risk</span></td><td>Send follow-up, monitor next 30 days</td></tr>
  <tr><td>0–39</td><td><span class="badge green">Loyal</span></td><td>Maintain — thank-you note, loyalty pricing</td></tr>
</table>

<h3>Section 3: Reorder Predictions</h3>
<p>Uses each customer's median inter-order gap to predict their next order date. Status labels:</p>
<ul>
  <li><span class="badge red">Overdue</span> — Gap exceeded by more than 14 days. Call immediately.</li>
  <li><span class="badge amber">Due Now</span> — Expected order within 0–7 days. Prepare quote.</li>
  <li><span class="badge blue">Due Soon</span> — Expected within 7–14 days. Stock the items.</li>
  <li><span class="badge green">On Track</span> — Not yet due. Monitor.</li>
</ul>

<h3>Section 4: Product Demand Trends</h3>
<p>Linear slope of monthly revenue per product, expressed as % change per month. Growing = &gt;+5%/mo, Declining = &lt;-5%/mo. Use this to decide stock levels and production planning.</p>

<h3>Section 5: Revenue Target Tracker</h3>
<p>Set your MD-approved monthly target in the number input. The tracker shows:</p>
<ul>
  <li><strong>Earned So Far:</strong> Actual revenue this month (up to the last invoice date in your data)</li>
  <li><strong>Full Month Projection:</strong> Current daily run rate × days in month</li>
  <li><strong>Gap:</strong> Shortfall or surplus vs target</li>
  <li><strong>Daily Rate Needed:</strong> How much per day is required for remaining days to hit target</li>
</ul>
<div class="callout danger">If Daily Rate Needed is significantly higher than Current Daily Run Rate, you need an immediate sales push or a target revision conversation.</div>

<h1 id="alerts">9. Alerts &amp; Quarantine</h1>
<h2>Alerts Tab</h2>
<p>Three business rules are evaluated on every pipeline run:</p>
<table>
  <tr><th>Rule</th><th>Trigger</th><th>Default Threshold</th></tr>
  <tr><td>Revenue Concentration</td><td>Top-5 customers exceed % of total revenue</td><td>Warn &gt;45%, Critical &gt;65%</td></tr>
  <tr><td>Low Repeat Rate</td><td>Less than X% of customers reordered</td><td>Warn below 35%</td></tr>
  <tr><td>Revenue Gap</td><td>A calendar month shows zero invoices</td><td>Warn always</td></tr>
</table>
<p>Click <strong>Acknowledge</strong> to dismiss an alert for the current session. Thresholds are configurable in the sidebar Pipeline Config.</p>
<h2>Quarantine Tab</h2>
<p>Rows that failed Consistency or Anomaly checks appear here. Review each row's Failure Reason column. Download the quarantine log as CSV for follow-up with your Tally operator.</p>

<h1 id="config">10. Pipeline Configuration</h1>
<p>Open the sidebar expander <strong>Pipeline Config v2.1</strong> to adjust:</p>
<table>
  <tr><th>Setting</th><th>What It Controls</th><th>Default</th></tr>
  <tr><td>Anomaly Sigma</td><td>How many standard deviations = anomaly flag</td><td>3.0</td></tr>
  <tr><td>Concentration FAIL %</td><td>Top-5 concentration that triggers critical alert</td><td>65%</td></tr>
  <tr><td>Repeat Rate WARN %</td><td>Repeat rate below which a warning fires</td><td>35%</td></tr>
</table>
<div class="callout warn">Config changes reset on page reload (session-state only). A future version will persist config to a file.</div>

<h1 id="faq">11. FAQ &amp; Troubleshooting</h1>
<h3>Q: No data appears after upload.</h3>
<p>Check that Skip Header Rows matches your Tally export. Standard Sales Register = 8. Try values 4, 6, 10 if 8 doesn't work. The pipeline error message will show which columns it couldn't find.</p>

<h3>Q: Transform drops too many rows (e.g. 3,985 → 300).</h3>
<p>This is usually correct. Tally exports contain many non-data rows (headers, totals, blank lines). The Transform stage only keeps rows it can identify as item-level transactions. If you believe real rows are being dropped, check the Quarantine tab.</p>

<h3>Q: Duplicate Invoices showing 200+ in DQ check.</h3>
<p>In Tally, one invoice can have multiple items — each item appears as a separate row with the same Voucher Number. This is expected. The duplicate check counts voucher number repetitions, not errors. A true duplicate would be two identical invoices sent to the same customer on the same day.</p>

<h3>Q: Customer filter doesn't show the name I'm looking for.</h3>
<p>Customer names come directly from the Tally Particulars field. Check for spelling variations — "Adani Enterprises" and "Adani Ent." are treated as different customers. Use the Raw Data tab to see the exact names in your data.</p>

<h3>Q: Revenue forecast seems too high / low.</h3>
<p>The forecast needs at least 3 months of history to be meaningful. With fewer months, the linear trend line has high uncertainty. The confidence band (whisker) will be wide — treat it as directional only, not precise.</p>

<h3>Q: Data resets when I refresh the page.</h3>
<p>This is by design. All data lives in session state only — re-uploading your CSV after a page refresh takes under 10 seconds. A future deployment on Railway with SQLite would persist data across sessions.</p>

</div>

<footer>
  Mangla Sales Intelligence v2.0 &nbsp;&bull;&nbsp; Enterprise Pipeline Dashboard
  &nbsp;&bull;&nbsp; Built for MD-level decision making
  &nbsp;&bull;&nbsp; Document generated May 2026
</footer>

</body>
</html>"""


# ====================== SIDEBAR ======================
st.sidebar.markdown("## 📁 Data Upload")
uploaded_files = st.sidebar.file_uploader(
    "Upload Tally CSV Files", type=["csv"], accept_multiple_files=True
)
skip_rows = st.sidebar.number_input(
    "Skip Header Rows", value=8, min_value=0,
    help="Tally Sales Register: usually 8 header rows"
)
st.sidebar.markdown("---")

# ── Guide download only — tour lives in the User Guide tab ──
guide_html = build_user_guide_html()
st.sidebar.download_button(
    "⬇  Download User Guide",
    data=guide_html.encode("utf-8"),
    file_name="Mangla_Sales_Intelligence_User_Guide.html",
    mime="text/html",
    use_container_width=True,
)

st.sidebar.markdown("*📖 Full tour & guide in the User Guide tab*")

st.sidebar.markdown("---")
chart_theme = st.sidebar.selectbox("Chart Theme", ["Light", "Dark"], index=0)
TEMPLATE = "plotly_white" if chart_theme == "Light" else "plotly_dark"

# ── Phase 3: Config Editor ──
with st.sidebar.expander(f"Pipeline Config v{PIPELINE_CONFIG['version']}"):
    overrides = st.session_state.get("config_overrides", {})
    overrides["anomaly_sigma"] = st.slider(
        "Anomaly Sigma Threshold", 2.0, 5.0,
        float(overrides.get("anomaly_sigma", PIPELINE_CONFIG["anomaly_sigma"])), 0.5
    )
    overrides["concentration_fail_pct"] = st.number_input(
        "Concentration FAIL % (top-5 customers)",
        min_value=30, max_value=95,
        value=int(overrides.get("concentration_fail_pct", PIPELINE_CONFIG["concentration_fail_pct"]))
    )
    overrides["repeat_rate_warn_pct"] = st.number_input(
        "Repeat Rate WARN % (below this = warning)",
        min_value=10, max_value=80,
        value=int(overrides.get("repeat_rate_warn_pct", PIPELINE_CONFIG["repeat_rate_warn_pct"]))
    )
    if st.button("Save Config"):
        st.session_state["config_overrides"] = overrides
        st.success("Config saved.")

st.sidebar.markdown("---")

# ── Run History in Sidebar ──
with st.sidebar.expander("Run History"):
    render_run_history()


# ====================== DATA LOADING ======================
# ====================== DATA LOADING ======================
if not uploaded_files:
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0F172A,#1E293B);border-radius:16px;
                padding:40px;margin-top:30px;box-shadow:0 4px 12px rgba(0,0,0,0.18);">
        <div style="font-size:11px;font-weight:700;letter-spacing:2px;text-transform:uppercase;
                    color:#475569;margin-bottom:12px;">PIPELINE NOT INITIALISED</div>
        <div style="font-size:22px;font-weight:800;color:#F1F5F9;margin-bottom:20px;">
            Mangla Sales Intelligence
        </div>
        <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-bottom:24px;">
            <div style="background:#1E293B;border:1px solid #334155;border-radius:10px;padding:16px;">
                <div style="font-size:11px;font-weight:700;color:#F59E0B;letter-spacing:1px;">STEP 1</div>
                <div style="font-size:13px;color:#CBD5E1;margin-top:6px;">Go to the sidebar and upload your Tally CSV files</div>
            </div>
            <div style="background:#1E293B;border:1px solid #334155;border-radius:10px;padding:16px;">
                <div style="font-size:11px;font-weight:700;color:#F59E0B;letter-spacing:1px;">STEP 2</div>
                <div style="font-size:13px;color:#CBD5E1;margin-top:6px;">Set Skip Header Rows = 8 for standard Tally export</div>
            </div>
            <div style="background:#1E293B;border:1px solid #334155;border-radius:10px;padding:16px;">
                <div style="font-size:11px;font-weight:700;color:#F59E0B;letter-spacing:1px;">STEP 3</div>
                <div style="font-size:13px;color:#CBD5E1;margin-top:6px;">Pipeline auto-runs: Ingest &rarr; Validate &rarr; Transform &rarr; Aggregate</div>
            </div>
        </div>
        <div style="font-size:12px;color:#475569;">
            Supported: CSV (Tally Sales Register) &nbsp;|&nbsp; Multi-unit batches &nbsp;|&nbsp;
            Rate format: 630.00/Nos auto-parsed
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Load raw CSVs (Bronze layer) ──
cfg = get_config()
raw_dfs_with_names = []
for file in uploaded_files:
    unit_name = file.name.replace('.csv', '').replace('_', ' ').title()
    try:
        df_raw = pd.read_csv(
            file, skiprows=skip_rows, dtype=str,
            sep=None, engine="python", on_bad_lines="skip"
        )
        raw_dfs_with_names.append((df_raw, unit_name))
    except Exception as e:
        st.error(f"Error reading {file.name}: {e}")

if not raw_dfs_with_names:
    st.error("No files could be read. Check Skip Header Rows value.")
    st.stop()

# ── Run Pipeline (Ingest -> Validate -> Transform -> Aggregate) ──
df, stage_results, run_record = run_pipeline(raw_dfs_with_names)

if df.empty:
    st.error("Pipeline produced no data. Check your CSV format and Skip Header Rows.")
    st.stop()

# ── Run DQ Engine on Silver layer ──
dq_results, dq_score, quarantine_df = run_dq_engine(df)
run_record.dq_score = dq_score
st.session_state["dq_results"]    = dq_results
st.session_state["dq_score"]      = dq_score
st.session_state["quarantine_df"] = quarantine_df
st.session_state["stage_results"] = stage_results

# ── Run Alert Engine ──
active_alerts = evaluate_alerts(df, cfg)
st.session_state["active_alerts"] = active_alerts

# ── Store Run History (keep last 50) ──
if "run_history" not in st.session_state:
    st.session_state["run_history"] = []
st.session_state["run_history"].append(run_record)
st.session_state["run_history"] = st.session_state["run_history"][-50:]


# ====================== PHASE 5: ENTERPRISE UX SHELL — SYSTEM HEADER ======================
_n_alerts = len(st.session_state.get("active_alerts", []))
_n_q_hdr  = len(st.session_state.get("quarantine_df", pd.DataFrame()))
_dq_s     = st.session_state.get("dq_score", 0)
_dq_label = "FAIL" if _dq_s < 50 else ("WARN" if _dq_s < 85 else "PASS")
_dq_col   = "#DC2626" if _dq_label == "FAIL" else ("#D97706" if _dq_label == "WARN" else "#059669")
_last_run = run_record.timestamp
_q_col    = "#F87171" if _n_q_hdr > 0 else "#475569"
_a_col    = "#F87171" if _n_alerts > 0 else "#475569"
_dq_s_str = str(int(round(_dq_s)))

def _stat_pill(label, value, value_color):
    return (
        '<div style="text-align:center;padding:0 16px;border-left:1px solid #1E3A5F;">'
        '<div style="font-size:9px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:#475569;margin-bottom:4px;">' + label + '</div>'
        '<div style="font-size:16px;font-weight:800;color:' + value_color + ';">' + value + '</div>'
        '</div>'
    )

header_html = (
    '<div style="background:linear-gradient(135deg,#0A1628 0%,#0F2041 50%,#0A1628 100%);'
    'border-radius:16px;padding:18px 28px;margin-bottom:16px;'
    'border:1px solid #1E3A5F;box-shadow:0 4px 24px rgba(0,0,0,0.3);">'
    '<div style="display:flex;align-items:center;gap:0;flex-wrap:wrap;">'

    # Left: branding
    '<div style="padding-right:24px;border-right:1px solid #1E3A5F;">'
    '<div style="font-size:10px;font-weight:700;letter-spacing:2.5px;text-transform:uppercase;color:#3B6FA0;margin-bottom:4px;">MANGLA SALES INTELLIGENCE</div>'
    '<div style="font-size:18px;font-weight:800;color:#F1F5F9;letter-spacing:-0.3px;">Enterprise Pipeline</div>'
    '</div>'

    # Stats row
    + _stat_pill("DQ Score",
        '<span style="color:' + _dq_col + ';">' + _dq_s_str + '%</span>'
        ' <span style="background:' + _dq_col + ';color:#fff;font-size:9px;font-weight:800;'
        'padding:2px 8px;border-radius:10px;vertical-align:middle;">' + _dq_label + '</span>',
        _dq_col)
    + _stat_pill("Quarantined", str(_n_q_hdr) + " rows", _q_col)
    + _stat_pill("Alerts", str(_n_alerts) + " active", _a_col)
    + _stat_pill("Last Run", _last_run, "#64748B")

    # MD VIEW badge
    + '<div style="margin-left:auto;">'
    '<div style="background:linear-gradient(135deg,#D97706,#F59E0B);'
    'color:#fff;font-size:10px;font-weight:800;letter-spacing:1.5px;'
    'text-transform:uppercase;padding:8px 18px;border-radius:20px;'
    'box-shadow:0 2px 8px rgba(217,119,6,0.4);">MD VIEW</div>'
    '</div>'

    '</div>'
    '</div>'
)
st.markdown(header_html, unsafe_allow_html=True)

# ── Pipeline Status Bar (Phase 2) ──
render_pipeline_bar(st.session_state.get("stage_results", []), cfg.get("version", "2.1"))

# ── DQ Banner (Phase 1) ──
render_dq_banner(
    st.session_state.get("dq_results", []),
    st.session_state.get("dq_score", 0),
    len(st.session_state.get("quarantine_df", pd.DataFrame())),
)

# ====================== FILTERS ======================
def keyword_match(series: pd.Series, query: str) -> pd.Series:
    """
    Keyword-based search: split query on spaces/commas, match rows where
    ALL tokens appear somewhere in the value (case-insensitive).
    Tolerates typos by also accepting any single-token partial match across
    the full token set — so 'suagr distil' still finds 'Sugar Distillery'.
    """
    if not query or not query.strip():
        return pd.Series([True] * len(series), index=series.index)
    tokens = [t.strip() for t in re.split(r'[\s,]+', query.strip()) if t.strip()]
    s = series.astype(str).str.lower()
    # ALL-tokens-AND match
    mask = pd.Series([True] * len(series), index=series.index)
    for tok in tokens:
        mask &= s.str.contains(re.escape(tok), na=False)
    if mask.any():
        return mask
    # Fallback: ANY token matches (handles partial / misspelled queries)
    any_mask = pd.Series([False] * len(series), index=series.index)
    for tok in tokens:
        any_mask |= s.str.contains(re.escape(tok), na=False)
    return any_mask

st.markdown("""
<style>
.filter-bar {
    background: linear-gradient(135deg, #F8FAFC, #FFFFFF);
    border: 1.5px solid #E2E8F0;
    border-radius: 14px;
    padding: 16px 20px 8px 20px;
    margin-bottom: 18px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.04);
}
.filter-bar label {
    font-size: 10px !important;
    font-weight: 700 !important;
    letter-spacing: 1.2px !important;
    text-transform: uppercase !important;
    color: #94A3B8 !important;
}
.filter-bar .stTextInput > div > div > input {
    border-radius: 8px !important;
    border: 1.5px solid #E2E8F0 !important;
    font-size: 13px !important;
    padding: 8px 12px !important;
    background: #FFFFFF !important;
    transition: border-color 0.2s, box-shadow 0.2s !important;
}
.filter-bar .stTextInput > div > div > input:focus {
    border-color: #F59E0B !important;
    box-shadow: 0 0 0 3px rgba(245,158,11,0.12) !important;
}
</style>
""", unsafe_allow_html=True)

with st.container():
    st.markdown('<div class="filter-bar">', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns([2, 2, 2, 1])
    with f1:
        sel_units = st.multiselect(
            "Unit / Source",
            df['Source_Unit'].unique(),
            default=df['Source_Unit'].unique(),
        )
    with f2:
        all_customers = sorted(df['Customer'].dropna().astype(str).unique().tolist())
        sel_customers = st.multiselect(
            "Search Customer",
            options=all_customers,
            placeholder="Type to search customers...",
            help="Select one or more customers. Type to filter the list.",
        )
    with f3:
        # Build combined order/narration unique values for dropdown
        order_vals = pd.concat([
            df['Order_No'].dropna().astype(str),
            df['Narration'].dropna().astype(str),
        ]).replace('', pd.NA).dropna()
        order_vals = sorted(set(v.strip() for v in order_vals if v.strip() and v.strip() not in ('nan','None','-')))
        sel_orders = st.multiselect(
            "Search Order / Narration",
            options=order_vals,
            placeholder="Type to search orders...",
            help="Select one or more order numbers or narrations.",
        )
    with f4:
        vd = df['Date'].dropna()
        if not vd.empty:
            mn, mx = vd.min().date(), vd.max().date()
            dr = st.date_input("Date Range", [mn, mx])
        else:
            dr = []
    st.markdown('</div>', unsafe_allow_html=True)

# ── Apply filters ──
df_f = df[df['Source_Unit'].isin(sel_units)].copy() if sel_units else df.copy()

if sel_customers:
    df_f = df_f[df_f['Customer'].astype(str).isin(sel_customers)]

if sel_orders:
    order_combined = (
        df_f['Order_No'].astype(str).fillna('') + ' ' +
        df_f['Narration'].astype(str).fillna('') + ' ' +
        df_f['Order_Ref'].astype(str).fillna('')
    )
    df_f = df_f[order_combined.apply(
        lambda cell: any(sel in cell for sel in sel_orders)
    )]

if len(dr) == 2:
    df_f = df_f[(df_f['Date'].dt.date >= dr[0]) & (df_f['Date'].dt.date <= dr[1])]

# ── Active filter summary ──
active_filters = []
if sel_customers:
    active_filters.append(f'Customer: {", ".join(sel_customers[:2])}{"…" if len(sel_customers) > 2 else ""}')
if sel_orders:
    active_filters.append(f'Order: {", ".join(sel_orders[:2])}{"…" if len(sel_orders) > 2 else ""}')
if active_filters:
    st.markdown(
        f'<div style="font-size:11px;color:#94A3B8;margin:-10px 0 10px 4px;">'
        f'Filtering by {" · ".join(active_filters)} — '
        f'<strong style="color:#0F172A;">{len(df_f):,} rows matched</strong></div>',
        unsafe_allow_html=True,
    )


# ====================== KPIs ======================
total_rev   = df_f['Amount'].sum()
n_orders    = df_f['Voucher_No'].nunique()
avg_ov      = total_rev / n_orders if n_orders > 0 else 0
n_cust      = df_f['Customer'].nunique()
cust_rev_s  = df_f.groupby('Customer')['Amount'].sum()
top5_conc   = cust_rev_s.nlargest(5).sum() / total_rev * 100 if total_rev > 0 else 0

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Revenue", fmt_inr(total_rev))
k2.metric("Invoices", f"{n_orders:,}")
k3.metric("Avg Invoice", fmt_inr(avg_ov))
k4.metric("Active Customers", f"{n_cust:,}")
k5.metric("Top-5 Conc.", f"{top5_conc:.1f}%",
          delta=f"{'⚠ High' if top5_conc > 60 else '✓ OK'}",
          delta_color="inverse" if top5_conc > 60 else "normal")

st.divider()

# ── Phase 5: Lineage helper ──
def lineage_tooltip(gold_table, silver_rows, raw_rows, source_files, quarantine_n):
    with st.expander("Source Lineage"):
        st.markdown(
            f"**Gold Layer:** `{gold_table}`\n"
            f"- Silver Layer: `clean_rows` ({silver_rows:,} rows)\n"
            f"- Bronze Layer: `raw_parsed` ({raw_rows:,} rows)\n"
            f"- Raw Zone: {', '.join(source_files)}\n"
            f"- {quarantine_n} rows quarantined"
        )

_silver_rows = len(df)
_raw_rows    = sum(s.rows_in for s in stage_results if s.name == "Ingest")
_src_files   = run_record.source_files
_n_q_lin     = len(st.session_state.get("quarantine_df", pd.DataFrame()))


# ====================== TABS ======================
_n_q      = len(st.session_state.get("quarantine_df", pd.DataFrame()))
_n_alerts = len([a for a in st.session_state.get("active_alerts", [])
                 if a.alert_id not in st.session_state.get("acked_alerts", set())])
_q_label  = "🚨 Quarantine (" + str(_n_q) + ")" if _n_q > 0 else "🚨 Quarantine"
_a_label  = "🔔 Alerts (" + str(_n_alerts) + ")" if _n_alerts > 0 else "🔔 Alerts"

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
    "📈 Trends",
    "👥 Customers",
    "📋 Orders",
    "📦 Items",
    "🔥 Insights",
    "🗂 Raw Data",
    _q_label,
    _a_label,
    "🔮 Predictions",
    "📖 User Guide",
])

# ── TAB 1: Trends ──
with tab1:
    render_spotlight(
        "Trends Tab",
        "Shows four views of your revenue over time: monthly bars, unit breakdown donut, "
        "weekly trend line, and a weekday heatmap. Use the Source Lineage expander below the "
        "charts to trace exactly where the data came from.",
        tip="Switch to Dark theme in the sidebar for boardroom presentations.",
        color="#6366F1", icon="📈"
    )
    c1, c2 = st.columns(2)
    with c1:
        if df_f['Date'].notna().any():
            monthly = (df_f.dropna(subset=['Date'])
                       .groupby(df_f.dropna(subset=['Date'])['Date'].dt.to_period('M'))['Amount']
                       .sum().reset_index())
            monthly['Date'] = monthly['Date'].astype(str)
            fig = px.bar(monthly, x='Date', y='Amount',
                         title="Monthly Revenue",
                         template=TEMPLATE, color_discrete_sequence=['#D97706'])
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        unit_rev = df_f.groupby('Source_Unit')['Amount'].sum().reset_index()
        fig2 = px.pie(unit_rev, values='Amount', names='Source_Unit',
                      title="Revenue by Unit", hole=0.5, template=TEMPLATE)
        st.plotly_chart(fig2, use_container_width=True)

    lineage_tooltip("monthly_revenue / unit_revenue", _silver_rows, _raw_rows, _src_files, _n_q_lin)

    c3, c4 = st.columns(2)
    with c3:
        if df_f['Date'].notna().any():
            weekly = (df_f.dropna(subset=['Date'])
                      .groupby(df_f.dropna(subset=['Date'])['Date'].dt.to_period('W'))['Amount']
                      .sum().reset_index())
            weekly['Date'] = weekly['Date'].astype(str)
            fig3 = px.line(weekly, x='Date', y='Amount',
                           title="Weekly Trend", markers=True, template=TEMPLATE)
            fig3.update_traces(line_color='#0F172A', line_width=2.5)
            st.plotly_chart(fig3, use_container_width=True)

    with c4:
        if df_f['Date'].notna().any():
            df_heat = df_f.dropna(subset=['Date']).copy()
            df_heat['Weekday'] = df_heat['Date'].dt.day_name()
            df_heat['Month']   = df_heat['Date'].dt.strftime('%b %Y')
            heat = df_heat.pivot_table(values='Amount', index='Weekday',
                                        columns='Month', aggfunc='sum', fill_value=0)
            weekday_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
            heat = heat.reindex([d for d in weekday_order if d in heat.index])
            fig4 = px.imshow(heat, text_auto='.2s', aspect='auto',
                             title="Weekday Heatmap", template=TEMPLATE)
            st.plotly_chart(fig4, use_container_width=True)


# ── TAB 2: Customers ──
with tab2:
    chart_type = st.radio(
        "View", ["Revenue Ranking", "Pareto (80/20)", "Monthly Trend by Customer"],
        horizontal=True, key="cust_chart"
    )

    if chart_type == "Revenue Ranking":
        top_n = st.slider("Top N", 5, 30, 15, key="cust_n")
        top_c = cust_rev_s.nlargest(top_n).reset_index()
        top_c.columns = ['Customer', 'Amount']
        fig = px.bar(top_c, x='Amount', y='Customer', orientation='h',
                     title=f"Top {top_n} Customers",
                     template=TEMPLATE, color='Amount', color_continuous_scale='Blues')
        fig.update_layout(coloraxis_showscale=False, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Pareto (80/20)":
        cp  = cust_rev_s.sort_values(ascending=False)
        cum = cp.cumsum() / cp.sum() * 100
        top = min(20, len(cp))
        fig = go.Figure()
        fig.add_bar(x=cp.head(top).index, y=cp.head(top).values,
                    name="Revenue", marker_color='#D97706')
        fig.add_scatter(x=cp.head(top).index, y=cum.head(top).values,
                        mode='lines+markers', name="Cumulative %",
                        yaxis='y2', line=dict(color='#DC2626', width=2))
        fig.add_hline(y=80, line_dash="dot", line_color="#10B981", yref='y2')
        fig.update_layout(
            title="Pareto Analysis",
            yaxis=dict(title="Revenue (₹)"),
            yaxis2=dict(title="Cumulative %", overlaying='y', side='right', range=[0, 105]),
            template=TEMPLATE
        )
        st.plotly_chart(fig, use_container_width=True)

    elif chart_type == "Monthly Trend by Customer":
        if df_f['Date'].notna().any():
            top5_c = cust_rev_s.nlargest(5).index.tolist()
            df_mom = df_f[df_f['Customer'].isin(top5_c)].dropna(subset=['Date']).copy()
            df_mom['Month'] = df_mom['Date'].dt.to_period('M').astype(str)
            mom_data = df_mom.groupby(['Month', 'Customer'])['Amount'].sum().reset_index()
            fig = px.line(mom_data, x='Month', y='Amount', color='Customer',
                          title="Top 5 Customer Trends", markers=True, template=TEMPLATE)
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    cs = (df_f.groupby('Customer')
          .agg(Revenue=('Amount','sum'), Invoices=('Voucher_No','nunique'),
               Items=('Item','nunique'), Qty=('Quantity','sum'),
               Avg_Order=('Amount','mean'))
          .sort_values('Revenue', ascending=False).reset_index())
    cs['Revenue'] = cs['Revenue'].map('₹{:,.0f}'.format)
    cs['Avg_Order'] = cs['Avg_Order'].map('₹{:,.0f}'.format)
    st.dataframe(cs, use_container_width=True, height=400)


# ── TAB 3: Orders ──
with tab3:
    order_chart = st.radio(
        "View", ["Order Value Distribution", "Orders by Customer", "Revenue by Industry"],
        horizontal=True, key="ord_chart"
    )

    ord_sum = (df_f.groupby(["Date", "Customer", "Voucher_No", "Order_Ref",
                             "Reference_Type", "Order_No", "Order_Date", "Narration"],
                            dropna=False)
               .agg(Items=("Item","nunique"), Total_Qty=("Quantity","sum"),
                    Total_Amt=("Amount","sum"))
               .reset_index())

    if order_chart == "Order Value Distribution":
        fig = px.histogram(ord_sum, x="Total_Amt", nbins=30,
                           title="Invoice Value Distribution",
                           template=TEMPLATE, color_discrete_sequence=["#D97706"])
        st.plotly_chart(fig, use_container_width=True)

    elif order_chart == "Orders by Customer":
        ord_by_cust = (ord_sum.groupby("Customer")
                       .agg(Invoices=("Voucher_No","nunique"), Revenue=("Total_Amt","sum"))
                       .sort_values("Revenue", ascending=False).head(15).reset_index())
        fig = px.bar(ord_by_cust, x="Customer", y="Revenue",
                     title="Top Customers (Invoice-level)",
                     template=TEMPLATE, color="Invoices", color_continuous_scale="Blues")
        fig.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig, use_container_width=True)

    elif order_chart == "Revenue by Industry":
        df_ind = df_f.copy()
        df_ind["Industry"] = df_ind["Customer"].apply(assign_industry)

        c_left, c_right = st.columns(2)
        with c_left:
            ind_rev = df_ind.groupby("Industry")["Amount"].sum().sort_values(ascending=False).reset_index()
            ind_rev.columns = ["Industry", "Revenue"]
            fig = px.pie(ind_rev, values="Revenue", names="Industry",
                        title="Revenue by Industry", hole=0.5, template=TEMPLATE)
            st.plotly_chart(fig, use_container_width=True)

        with c_right:
            ind_bar = df_ind.groupby("Industry")["Amount"].sum().sort_values(ascending=True).reset_index()
            ind_bar.columns = ["Industry", "Revenue"]
            fig2 = px.bar(ind_bar, x="Revenue", y="Industry", orientation="h",
                         title="Industry Breakdown", template=TEMPLATE,
                         color="Revenue", color_continuous_scale="Blues")
            fig2.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True)

        unmatched = df_ind[df_ind["Industry"] == "Other / Miscellaneous"]["Customer"].unique()
        if len(unmatched) > 0:
            with st.expander(f"⚙ {len(unmatched)} customers tagged as 'Other'"):
                st.write(sorted(unmatched.tolist()))

    st.divider()
    ord_disp = ord_sum.copy()
    ord_disp["Date"] = pd.to_datetime(ord_disp["Date"]).dt.strftime("%d-%b-%Y")
    ord_disp["Total_Amt"] = ord_disp["Total_Amt"].map("₹{:,.0f}".format)
    st.dataframe(ord_disp, use_container_width=True, height=420)


# ── TAB 4: Items ──
with tab4:
    item_chart = st.radio(
        "View", ["Revenue Ranking", "Qty Ranking", "Rate Distribution", "Customer × Item Heatmap"],
        horizontal=True, key="item_chart"
    )

    item_rev = df_f.groupby('Item')['Amount'].sum().sort_values(ascending=False)

    if item_chart == "Revenue Ranking":
        top_n = st.slider("Top N", 5, 30, 15, key="item_n")
        top_i = item_rev.head(top_n).reset_index()
        top_i.columns = ['Item','Amount']
        fig = px.bar(top_i, x='Amount', y='Item', orientation='h',
                     title=f"Top {top_n} Items",
                     template=TEMPLATE, color='Amount', color_continuous_scale='Viridis')
        fig.update_layout(coloraxis_showscale=False, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

    elif item_chart == "Qty Ranking":
        item_qty = df_f.groupby('Item')['Quantity'].sum().sort_values(ascending=False).head(15)
        fig = px.bar(item_qty.reset_index(), x='Quantity', y='Item', orientation='h',
                     title="Top 15 by Quantity",
                     template=TEMPLATE, color='Quantity', color_continuous_scale='Blues')
        fig.update_layout(coloraxis_showscale=False, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

    elif item_chart == "Rate Distribution":
        df_rates = df_f[df_f['Rate'].notna() & (df_f['Rate'] > 0)].copy()
        if not df_rates.empty:
            top_items_for_rate = df_rates.groupby('Item')['Rate'].median().nlargest(12).index
            df_rates_top = df_rates[df_rates['Item'].isin(top_items_for_rate)]
            fig = px.box(df_rates_top, x='Item', y='Rate',
                         title="Rate Distribution (Top 12)",
                         template=TEMPLATE, color='Item')
            fig.update_layout(showlegend=False, xaxis_tickangle=-30)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No rate data available.")

    elif item_chart == "Customer × Item Heatmap":
        top10c = df_f.groupby('Customer')['Amount'].sum().nlargest(10).index
        top10i = df_f.groupby('Item')['Amount'].sum().nlargest(10).index
        heat = (df_f[df_f['Customer'].isin(top10c) & df_f['Item'].isin(top10i)]
                .pivot_table(values='Amount', index='Customer', columns='Item', aggfunc='sum', fill_value=0))
        if not heat.empty:
            fig = px.imshow(heat, text_auto='.2s', aspect='auto',
                            title="Top Customers × Top Items",
                            template=TEMPLATE, color_continuous_scale='Blues')
            st.plotly_chart(fig, use_container_width=True)

    st.divider()
    it = (df_f.groupby(['Item', 'Item_Detail'])
          .agg(Revenue=('Amount','sum'), Qty=('Quantity','sum'),
               Avg_Rate=('Rate','mean'), Customers=('Customer','nunique'),
               Invoices=('Voucher_No','nunique'))
          .sort_values('Revenue', ascending=False).reset_index())
    it['Revenue'] = it['Revenue'].map('₹{:,.0f}'.format)
    it['Avg_Rate'] = it['Avg_Rate'].map(lambda x: f'₹{x:,.2f}' if pd.notna(x) else '--')
    st.dataframe(it, use_container_width=True, height=400)


# ── TAB 5: Insights ──
with tab5:
    insights = generate_insights(df_f)

    if not insights:
        st.info("Upload data to generate insights.")
    else:
        order = {'critical':0, 'warning':1, 'positive':2, 'info':3}
        insights.sort(key=lambda x: order.get(x['type'], 5))

        for ins in insights:
            render_insight_card(ins)

    st.divider()
    st.markdown("#### 80/20 Analysis")
    cp  = cust_rev_s.sort_values(ascending=False)
    cum = cp.cumsum() / cp.sum() * 100
    top = min(15, len(cp))
    fig = go.Figure()
    fig.add_bar(x=cp.head(top).index, y=cp.head(top).values,
                name="Revenue (₹)", marker_color='#0F172A', opacity=0.9)
    fig.add_scatter(x=cp.head(top).index, y=cum.head(top).values,
                    mode='lines+markers', name="Cumulative %",
                    yaxis='y2', line=dict(color='#F59E0B', width=2))
    fig.add_hline(y=80, line_dash="dot", line_color="#DC2626", yref='y2')
    fig.update_layout(
        yaxis=dict(title="Revenue (₹)"),
        yaxis2=dict(title="Cumulative %", overlaying='y', side='right', range=[0, 105]),
        template=TEMPLATE, legend=dict(orientation='h', y=1.1)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Weekly Action Checklist")
    top3_cust = cust_rev_s.nlargest(3).index.tolist()
    top3_items = df_f.groupby('Item')['Amount'].sum().nlargest(3).index.tolist()
    checklist = [
        f"📞 Call {top3_cust[0] if top3_cust else 'top customer'}",
        f"📦 Stock check: {', '.join(top3_items[:2]) if top3_items else 'top items'}",
        "🔄 Follow up one-time buyers",
        "📋 Audit narration-only orders",
    ]
    for item in checklist:
        st.checkbox(item, key=f"chk_{item[:15]}")


# ── TAB 6: Raw Data ──
with tab6:
    unit_filter = st.multiselect(
        "Filter by Unit",
        options=df_f["Source_Unit"].unique(),
        default=df_f["Source_Unit"].unique(),
        key="raw_unit",
    )
    df_unit = df_f[df_f["Source_Unit"].isin(unit_filter)] if unit_filter else df_f.copy()

    # Bidirectional filters: Customer ↔ Item
    raw_cust_sel = st.session_state.get("raw_cust", [])
    raw_item_sel = st.session_state.get("raw_item", [])

    if raw_cust_sel:
        df_for_items = df_unit[df_unit["Customer"].isin(raw_cust_sel)]
    else:
        df_for_items = df_unit
    available_items = sorted(df_for_items["Item"].dropna().unique().tolist())

    if raw_item_sel:
        df_for_custs = df_unit[df_unit["Item"].isin(raw_item_sel)]
    else:
        df_for_custs = df_unit
    available_custs = sorted(df_for_custs["Customer"].dropna().unique().tolist())

    valid_cust_sel = [c for c in raw_cust_sel if c in available_custs]
    valid_item_sel = [i for i in raw_item_sel if i in available_items]

    c1, c2 = st.columns(2)
    with c1:
        cust_filter = st.multiselect(
            "Filter by Customer", options=available_custs,
            default=valid_cust_sel, key="raw_cust",
        )
    with c2:
        item_filter = st.multiselect(
            "Filter by Item", options=available_items,
            default=valid_item_sel, key="raw_item",
        )

    disp = df_unit.copy()
    if cust_filter:
        disp = disp[disp["Customer"].isin(cust_filter)]
    if item_filter:
        disp = disp[disp["Item"].isin(item_filter)]

    n_rows = len(disp)
    rev_total = disp["Amount"].sum()
    st.caption(f"**{n_rows:,}** rows | **{fmt_inr(rev_total)}** revenue")

    # Display ALL guaranteed columns (no hidden fields)
    disp_show = disp.copy()
    disp_show["Date"] = disp_show["Date"].dt.strftime("%d-%b-%Y")

    st.dataframe(
        disp_show[[
            "Date", "Customer", "Voucher_No", "Order_No", "Order_Date", "Order_Ref",
            "Reference_Type", "Narration", "Item", "Item_Detail", "Quantity", "Qty_Unit",
            "Rate", "Rate_Unit", "Amount", "Source_Unit"
        ]],
        use_container_width=True, height=460
    )

    # Downloads include all columns
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "⬇ Download Filtered Data",
            disp_show.to_csv(index=False).encode("utf-8"),
            "mangla_filtered.csv", "text/csv",
        )
    with c2:
        summary = (disp.groupby(["Customer", "Item"])
                   .agg(Revenue=("Amount","sum"), Qty=("Quantity","sum"),
                        Invoices=("Voucher_No","nunique"))
                   .reset_index())
        st.download_button(
            "⬇ Download Summary",
            summary.to_csv(index=False).encode("utf-8"),
            "mangla_summary.csv", "text/csv",
        )


# ── TAB 7: Quarantine ──
with tab7:
    qdf = st.session_state.get("quarantine_df", pd.DataFrame())

    if qdf.empty:
        st.markdown("""
        <div style="background:#ECFDF5;border:1.5px solid #059669;border-radius:12px;
                    padding:32px;text-align:center;margin-top:16px;">
            <div style="font-size:20px;font-weight:800;color:#059669;">All Clear</div>
            <div style="font-size:13px;color:#065F46;margin-top:8px;">
                No rows were quarantined. Data passed all quality checks.
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        n_fail = (qdf["Severity"] == "FAIL").sum()
        n_warn = (qdf["Severity"] == "WARN").sum()

        q1, q2, q3 = st.columns(3)
        q1.metric("Total Flagged Rows", f"{len(qdf):,}")
        q2.metric("FAIL-level Rows", f"{n_fail:,}")
        q3.metric("WARN-level Rows", f"{n_warn:,}")

        st.markdown("---")
        st.markdown("#### Quarantined Row Details")

        disp_q = qdf.copy()
        if "Date" in disp_q.columns and pd.api.types.is_datetime64_any_dtype(disp_q["Date"]):
            disp_q["Date"] = disp_q["Date"].dt.strftime("%d-%b-%Y")
        if "Amount" in disp_q.columns:
            disp_q["Amount"] = disp_q["Amount"].apply(
                lambda x: f"Rs.{x:,.0f}" if pd.notna(x) else "--"
            )

        st.dataframe(disp_q, use_container_width=True, height=420)

        st.markdown("---")
        st.markdown("#### DQ Check Breakdown")
        dq_res = st.session_state.get("dq_results", [])
        color_map = {"PASS": "#059669", "WARN": "#D97706", "FAIL": "#DC2626", "INFO": "#3B82F6"}
        for r in dq_res:
            col = color_map.get(r.status, "#64748B")
            bg  = {"PASS": "#ECFDF5", "WARN": "#FFFBEB", "FAIL": "#FEF2F2", "INFO": "#EFF6FF"}.get(r.status, "#F8FAFC")
            st.markdown(f"""
            <div style="background:{bg};border-left:4px solid {col};border-radius:8px;
                        padding:12px 18px;margin-bottom:8px;display:flex;
                        align-items:center;gap:16px;">
                <div style="font-size:12px;font-weight:800;color:{col};
                            min-width:60px;text-align:center;
                            background:{col}22;border-radius:4px;padding:4px 8px;">
                    {r.status}
                </div>
                <div>
                    <div style="font-weight:700;color:#0F172A;font-size:13px;">{r.check_name}</div>
                    <div style="font-size:12px;color:#64748B;margin-top:2px;">{r.detail}</div>
                </div>
                <div style="margin-left:auto;font-size:18px;font-weight:800;color:{col};">
                    {r.metric}
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.download_button(
            "Download Quarantine Log",
            qdf.to_csv(index=False).encode("utf-8"),
            "mangla_quarantine.csv",
            "text/csv",
        )


# ── TAB 8: Alerts ──
with tab8:
    render_alerts_tab(st.session_state.get("active_alerts", []))


# ── TAB 9: Predictions ──
with tab9:
    st.markdown(
        '<div style="font-size:11px;font-weight:700;letter-spacing:1.5px;text-transform:uppercase;'
        'color:#94A3B8;margin-bottom:4px;">POWERED BY WEIGHTED REGRESSION + RFM SCORING</div>',
        unsafe_allow_html=True
    )

    if df_f.empty or not df_f["Date"].notna().any():
        st.info("Need date-stamped data to generate predictions.")
    else:
        # ── Section 1: Revenue Forecast ──
        st.markdown("### Next Month Revenue Forecast")
        forecast, lower, upper, monthly_ext, slope_pct = predict_next_month_revenue(df_f)

        if forecast is not None:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_prediction_card(
                    "Forecast", fmt_inr(forecast), "Next month projection",
                    "#6366F1", "🔮"
                )
            with c2:
                render_prediction_card(
                    "Lower Bound", fmt_inr(lower), "95% confidence floor",
                    "#10B981", "↓"
                )
            with c3:
                render_prediction_card(
                    "Upper Bound", fmt_inr(upper), "95% confidence ceiling",
                    "#F59E0B", "↑"
                )
            with c4:
                slope_label = ("+" if slope_pct >= 0 else "") + str(round(slope_pct, 1)) + "% / mo"
                slope_color = "#10B981" if slope_pct >= 0 else "#DC2626"
                render_prediction_card(
                    "Trend Slope", slope_label, "Weighted monthly growth rate",
                    slope_color, "📈"
                )

            # Chart: actual + forecast
            if monthly_ext is not None and len(monthly_ext) > 0:
                monthly_ext["Month_Str"] = monthly_ext["Month"].astype(str)
                actual = monthly_ext[~monthly_ext.get("_forecast", pd.Series([False]*len(monthly_ext))).astype(bool)]
                fc_row = monthly_ext[monthly_ext.get("_forecast", pd.Series([False]*len(monthly_ext))).astype(bool)]

                fig_fc = go.Figure()
                fig_fc.add_bar(
                    x=actual["Month_Str"], y=actual["Revenue"],
                    name="Actual Revenue", marker_color="#6366F1", opacity=0.85
                )
                if not fc_row.empty:
                    # Confidence band as invisible scatter with fill
                    fig_fc.add_scatter(
                        x=[fc_row["Month_Str"].iloc[0], fc_row["Month_Str"].iloc[0]],
                        y=[lower, upper],
                        mode="markers", marker=dict(size=0),
                        showlegend=False
                    )
                    fig_fc.add_bar(
                        x=fc_row["Month_Str"], y=fc_row["Revenue"],
                        name="Forecast", marker_color="#F59E0B",
                        marker_pattern_shape="/", opacity=0.9
                    )
                    fig_fc.add_scatter(
                        x=fc_row["Month_Str"], y=[upper],
                        error_y=dict(type="data", array=[upper - forecast],
                                     arrayminus=[forecast - lower], visible=True,
                                     color="#94A3B8", thickness=2, width=8),
                        mode="markers", marker=dict(color="#F59E0B", size=10),
                        name="95% CI"
                    )
                fig_fc.update_layout(
                    template=TEMPLATE, barmode="overlay",
                    title="Revenue Actuals + 1-Month Forecast",
                    yaxis_title="Revenue (₹)", xaxis_title="Month",
                    legend=dict(orientation="h", y=1.1)
                )
                st.plotly_chart(fig_fc, use_container_width=True)
        else:
            st.warning("Need at least 3 months of data for revenue forecast.")

        st.divider()

        # ── Section 2: Customer Churn Risk ──
        st.markdown("### Customer Churn Risk (RFM Scoring)")
        churn_df = predict_churn_risk(df_f)

        if not churn_df.empty:
            high   = churn_df[churn_df["Risk_Label"] == "High Risk"]
            medium = churn_df[churn_df["Risk_Label"] == "Medium Risk"]
            loyal  = churn_df[churn_df["Risk_Label"] == "Loyal"]

            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                render_prediction_card(
                    "High Risk", str(len(high)) + " customers",
                    "Churn score ≥ 70 — immediate action needed", "#DC2626", "🔴"
                )
            with rc2:
                render_prediction_card(
                    "Medium Risk", str(len(medium)) + " customers",
                    "Churn score 40-69 — monitor closely", "#F59E0B", "🟡"
                )
            with rc3:
                render_prediction_card(
                    "Loyal", str(len(loyal)) + " customers",
                    "Churn score < 40 — healthy relationship", "#059669", "🟢"
                )

            # Scatter: Days Since vs Revenue, colored by risk
            fig_churn = px.scatter(
                churn_df,
                x="Days_Since", y="Revenue",
                color="Risk_Label",
                size="Orders",
                hover_name="Customer",
                hover_data={"Churn_Score": True, "Avg_Gap_Days": True},
                color_discrete_map={
                    "High Risk": "#DC2626",
                    "Medium Risk": "#F59E0B",
                    "Loyal": "#059669",
                },
                title="Customer Churn Map — Recency vs Revenue",
                labels={"Days_Since": "Days Since Last Order", "Revenue": "Total Revenue (₹)"},
                template=TEMPLATE,
            )
            fig_churn.update_traces(marker=dict(line=dict(width=1, color="#FFFFFF")))
            st.plotly_chart(fig_churn, use_container_width=True)

            # Table: high risk only
            if not high.empty:
                st.markdown("**High Risk Customers — Action Required**")
                disp_churn = high.copy()
                disp_churn["Revenue"] = disp_churn["Revenue"].apply(fmt_inr)
                disp_churn["Churn_Score"] = disp_churn["Churn_Score"].apply(lambda x: str(x) + " / 100")
                st.dataframe(disp_churn, use_container_width=True, height=280)

        st.divider()

        # ── Section 3: Reorder Predictions ──
        st.markdown("### Predicted Reorder Dates — Top Customers")
        reorder_df = predict_reorder_dates(df_f, top_n=15)

        if not reorder_df.empty:
            # Status counts
            overdue  = (reorder_df["Status"] == "Overdue").sum()
            due_now  = (reorder_df["Status"] == "Due Now").sum()
            due_soon = (reorder_df["Status"] == "Due Soon").sum()

            rr1, rr2, rr3 = st.columns(3)
            with rr1:
                render_prediction_card("Overdue", str(overdue) + " customers",
                    "Order gap exceeded — call now", "#DC2626", "🚨")
            with rr2:
                render_prediction_card("Due This Week", str(due_now) + " customers",
                    "Expected order any day", "#F59E0B", "⏰")
            with rr3:
                render_prediction_card("Due in 14 Days", str(due_soon) + " customers",
                    "Prepare quotes and stock", "#6366F1", "📅")

            # Timeline chart
            reorder_disp = reorder_df.copy()
            status_colors = {
                "Overdue":   "#DC2626",
                "Due Now":   "#F59E0B",
                "Due Soon":  "#6366F1",
                "On Track":  "#059669",
            }
            reorder_disp["Color"] = reorder_disp["Status"].map(status_colors)

            fig_ro = px.bar(
                reorder_disp, x="Days_Until", y="Customer", orientation="h",
                color="Status",
                color_discrete_map=status_colors,
                hover_data={"Predicted_Next": True, "Avg_Gap_Days": True, "Revenue": True},
                title="Days Until Predicted Reorder (negative = overdue)",
                template=TEMPLATE,
            )
            fig_ro.add_vline(x=0, line_dash="dash", line_color="#94A3B8", line_width=1.5)
            fig_ro.add_vline(x=14, line_dash="dot", line_color="#6366F1", line_width=1,
                             annotation_text="14d", annotation_position="top")
            fig_ro.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_ro, use_container_width=True)

            # Table
            disp_ro = reorder_df.copy()
            disp_ro["Revenue"] = disp_ro["Revenue"].apply(fmt_inr)
            st.dataframe(disp_ro.drop(columns=["Color"], errors="ignore"),
                         use_container_width=True, height=320)

        st.divider()

        # ── Section 4: Item Trend Forecast ──
        st.markdown("### Product Demand Trends")
        item_trends = predict_item_trends(df_f, top_n=12)

        if not item_trends.empty:
            growing   = (item_trends["Direction"] == "Growing").sum()
            stable    = (item_trends["Direction"] == "Stable").sum()
            declining = (item_trends["Direction"] == "Declining").sum()

            it1, it2, it3 = st.columns(3)
            with it1:
                render_prediction_card("Growing", str(growing) + " products",
                    "Revenue trend > +5% / month", "#059669", "📈")
            with it2:
                render_prediction_card("Stable", str(stable) + " products",
                    "Trend within ±5% / month", "#6366F1", "➡")
            with it3:
                render_prediction_card("Declining", str(declining) + " products",
                    "Revenue trend < -5% / month", "#DC2626", "📉")

            dir_colors = {"Growing": "#059669", "Stable": "#6366F1", "Declining": "#DC2626"}
            fig_items = px.bar(
                item_trends.sort_values("Trend_Pct"),
                x="Trend_Pct", y="Item", orientation="h",
                color="Direction",
                color_discrete_map=dir_colors,
                title="Monthly Revenue Trend % per Product",
                labels={"Trend_Pct": "Trend (% / month)", "Item": ""},
                template=TEMPLATE,
            )
            fig_items.add_vline(x=0, line_color="#94A3B8", line_width=1.5)
            fig_items.add_vline(x=5,  line_dash="dot", line_color="#059669", line_width=1)
            fig_items.add_vline(x=-5, line_dash="dot", line_color="#DC2626", line_width=1)
            st.plotly_chart(fig_items, use_container_width=True)

            disp_it = item_trends.copy()
            disp_it["Avg_Monthly_Rev"] = disp_it["Avg_Monthly_Rev"].apply(fmt_inr)
            disp_it["Last_3M_Rev"]     = disp_it["Last_3M_Rev"].apply(fmt_inr)
            disp_it["Trend_Pct"]       = disp_it["Trend_Pct"].apply(
                lambda x: ("+" if x >= 0 else "") + str(x) + "%"
            )
            st.dataframe(disp_it, use_container_width=True, height=320)

        st.divider()

        # ── Section 5: Revenue Target Tracker ──
        st.markdown("### Revenue Target Tracker — Current Month")

        # Target input — remember across reruns in session state
        default_target = st.session_state.get(
            "rev_target",
            round(total_rev / max(df_f["Date"].dropna().dt.to_period("M").nunique(), 1) * 1.1, -4)
        )
        t_col1, t_col2 = st.columns([3, 1])
        with t_col1:
            target_input = st.number_input(
                "Set Monthly Revenue Target (₹)",
                min_value=10_000,
                max_value=100_000_000,
                value=int(default_target),
                step=50_000,
                format="%d",
                help="Enter your MD-approved monthly revenue target. "
                     "Projection uses current month's daily run rate.",
            )
        with t_col2:
            st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
            if st.button("Set Target", type="primary"):
                st.session_state["rev_target"] = target_input

        tracker = predict_revenue_target(df_f, float(target_input))

        if tracker is None:
            st.warning("Need current-month data with dates to compute target tracking.")
        else:
            sc = tracker["status_color"]
            sl = tracker["status_label"]

            # ── KPI row ──
            tk1, tk2, tk3, tk4, tk5 = st.columns(5)
            with tk1:
                render_prediction_card(
                    "Target", fmt_inr(tracker["target"]),
                    tracker["month_str"], "#6366F1", "🎯"
                )
            with tk2:
                render_prediction_card(
                    "Earned So Far", fmt_inr(tracker["earned_so_far"]),
                    "Day " + str(tracker["days_elapsed"]) + " of " + str(tracker["days_total"]),
                    "#0EA5E9", "💰"
                )
            with tk3:
                render_prediction_card(
                    "Full Month Projection", fmt_inr(tracker["projected_full"]),
                    str(round(tracker["pct_of_target"], 1)) + "% of target",
                    sc, "📊"
                )
            with tk4:
                gap_sign = "-" if tracker["gap"] > 0 else "+"
                gap_color = "#DC2626" if tracker["gap"] > 0 else "#059669"
                render_prediction_card(
                    "Gap to Target", gap_sign + fmt_inr(abs(tracker["gap"])),
                    "Shortfall" if tracker["gap"] > 0 else "Surplus",
                    gap_color, "↕"
                )
            with tk5:
                render_prediction_card(
                    "Status", sl,
                    str(tracker["days_remaining"]) + " days remaining",
                    sc, "🚦"
                )

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            # ── Visual progress gauge ──
            fill     = tracker["fill_pct"]
            proj     = min(tracker["projection_pct"], 100)
            fill_w   = str(round(fill, 1))
            proj_w   = str(round(proj, 1))
            days_pct = str(round(tracker["days_elapsed"] / tracker["days_total"] * 100, 1))

            gauge_html = (
                '<div style="background:#FFFFFF;border:1.5px solid #E2E8F0;border-radius:14px;'
                'padding:20px 24px;box-shadow:0 2px 10px rgba(0,0,0,0.05);">'

                # Labels row
                '<div style="display:flex;justify-content:space-between;margin-bottom:10px;">'
                '<span style="font-size:11px;font-weight:700;letter-spacing:1px;'
                'text-transform:uppercase;color:#94A3B8;">Revenue Progress</span>'
                '<span style="font-size:11px;font-weight:700;color:' + sc + ';">'
                + sl + ' &nbsp;&bull;&nbsp; ' + str(round(fill, 1)) + '% earned</span>'
                '</div>'

                # Earned bar
                '<div style="position:relative;height:28px;background:#F1F5F9;'
                'border-radius:8px;overflow:hidden;margin-bottom:8px;">'
                '<div style="position:absolute;left:0;top:0;height:100%;width:' + fill_w + '%;'
                'background:linear-gradient(90deg,' + sc + ',' + sc + 'CC);'
                'border-radius:8px;transition:width 0.4s ease;"></div>'
                # Projection ghost
                '<div style="position:absolute;left:' + fill_w + '%;top:0;height:100%;'
                'width:' + str(round(max(proj - fill, 0), 1)) + '%;'
                'background:' + sc + '33;border-radius:0 8px 8px 0;"></div>'
                '<div style="position:absolute;left:0;top:0;height:100%;width:100%;'
                'display:flex;align-items:center;padding:0 12px;">'
                '<span style="font-size:12px;font-weight:700;color:#fff;'
                'text-shadow:0 1px 2px rgba(0,0,0,0.3);">'
                + fmt_inr(tracker["earned_so_far"]) + ' earned</span>'
                '</div>'
                '</div>'

                # Day progress bar
                '<div style="position:relative;height:10px;background:#F1F5F9;'
                'border-radius:6px;overflow:hidden;margin-bottom:8px;">'
                '<div style="position:absolute;left:0;top:0;height:100%;width:' + days_pct + '%;'
                'background:#CBD5E1;border-radius:6px;"></div>'
                '</div>'
                '<div style="display:flex;justify-content:space-between;font-size:10px;color:#94A3B8;">'
                '<span>Day 1</span>'
                '<span>Day ' + str(tracker["days_elapsed"]) + ' (today) &nbsp; '
                + days_pct + '% of month elapsed</span>'
                '<span>Day ' + str(tracker["days_total"]) + '</span>'
                '</div>'

                '</div>'
            )
            st.markdown(gauge_html, unsafe_allow_html=True)

            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

            # ── Daily run rate advice ──
            rate_col1, rate_col2 = st.columns(2)
            with rate_col1:
                render_prediction_card(
                    "Current Daily Run Rate",
                    fmt_inr(tracker["daily_rate_actual"]),
                    "Average revenue per day this month",
                    "#0EA5E9", "📅"
                )
            with rate_col2:
                needed_color = "#DC2626" if tracker["daily_rate_needed"] > tracker["daily_rate_actual"] * 1.2 \
                               else ("#D97706" if tracker["daily_rate_needed"] > tracker["daily_rate_actual"] \
                               else "#059669")
                render_prediction_card(
                    "Daily Rate Needed to Hit Target",
                    fmt_inr(tracker["daily_rate_needed"]) if tracker["days_remaining"] > 0 else "Target period closed",
                    "Required for remaining " + str(tracker["days_remaining"]) + " days",
                    needed_color, "⚡"
                )

            # ── Month-over-month sparkline with target line ──
            if df_f["Date"].notna().any():
                dated2 = df_f.dropna(subset=["Date"]).copy()
                dated2["_month"] = dated2["Date"].dt.to_period("M")
                monthly_rev = dated2.groupby("_month")["Amount"].sum().reset_index()
                monthly_rev.columns = ["Month", "Revenue"]
                monthly_rev["Month_Str"] = monthly_rev["Month"].astype(str)

                fig_tgt = go.Figure()
                fig_tgt.add_bar(
                    x=monthly_rev["Month_Str"], y=monthly_rev["Revenue"],
                    name="Monthly Revenue",
                    marker_color=[sc if m == str(tracker["month_str"][:7]) or
                                  m == monthly_rev["Month_Str"].iloc[-1]
                                  else "rgba(99,102,241,0.25)"
                                  for m in monthly_rev["Month_Str"]],
                )
                fig_tgt.add_hline(
                    y=tracker["target"],
                    line_dash="dash", line_color="#DC2626", line_width=2,
                    annotation_text="Target: " + fmt_inr(tracker["target"]),
                    annotation_position="top right",
                    annotation_font_color="#DC2626",
                )
                if tracker["projected_full"] > 0 and tracker["days_remaining"] > 0:
                    fig_tgt.add_hline(
                        y=tracker["projected_full"],
                        line_dash="dot", line_color=sc, line_width=1.5,
                        annotation_text="Projected: " + fmt_inr(tracker["projected_full"]),
                        annotation_position="bottom right",
                        annotation_font_color=sc,
                    )
                fig_tgt.update_layout(
                    template=TEMPLATE,
                    title="Monthly Revenue vs Target",
                    yaxis_title="Revenue (₹)",
                    showlegend=False,
                )
                st.plotly_chart(fig_tgt, use_container_width=True)

        st.markdown(
            '<div style="font-size:11px;color:#94A3B8;margin-top:16px;">'
            'Forecasts use weighted linear regression on historical monthly data. '
            'RFM churn scores combine recency (50%), frequency (30%), and revenue (20%). '
            'Reorder dates use median inter-order gap per customer. '
            'Target tracker projects full-month revenue from current daily run rate. '
            'Minimum 2-3 months of data recommended for reliable predictions.'
            '</div>',
            unsafe_allow_html=True
        )


# ── TAB 10: User Guide ──
with tab10:
    guide_html_content = build_user_guide_html()

    # ── Cover header ──
    st.markdown(
        '<div style="background:linear-gradient(135deg,#0A1628,#1E3A5F);border-radius:14px;'
        'padding:24px 32px;margin-bottom:20px;">'
        '<div style="font-size:10px;font-weight:700;letter-spacing:2px;text-transform:uppercase;'
        'color:#3B6FA0;margin-bottom:8px;">USER DOCUMENTATION v2.0</div>'
        '<div style="font-size:22px;font-weight:800;color:#F1F5F9;margin-bottom:6px;">'
        'Mangla Sales Intelligence — User Guide</div>'
        '<div style="font-size:13px;color:#64748B;">Enterprise Pipeline Dashboard · MD Reference</div>'
        '</div>',
        unsafe_allow_html=True
    )

    dl1, dl2 = st.columns([3, 1])
    with dl2:
        st.download_button(
            "⬇ Download Full Guide (HTML)",
            data=guide_html_content.encode("utf-8"),
            file_name="Mangla_Sales_Intelligence_User_Guide.html",
            mime="text/html",
            use_container_width=True,
        )

    st.divider()

    # ══════════════════════════════════════════
    # SECTION A: INTERACTIVE APP TOUR
    # ══════════════════════════════════════════
    total_steps = len(TOUR_STEPS)

    # Initialize tour state
    if "tour_step" not in st.session_state:
        st.session_state["tour_step"] = 1

    step_n = st.session_state["tour_step"]

    # Tour header bar
    prog_pct = int(step_n / total_steps * 100)
    prog_bar = (
        '<div style="background:#FFFFFF;border:1.5px solid #E2E8F0;border-radius:14px;'
        'padding:16px 24px;margin-bottom:16px;">'
        '<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;">'
        '<div>'
        '<div style="font-size:10px;font-weight:700;letter-spacing:2px;text-transform:uppercase;'
        'color:#6366F1;">▶ APP TOUR</div>'
        '<div style="font-size:16px;font-weight:800;color:#0F172A;margin-top:2px;">'
        'Step ' + str(step_n) + ' of ' + str(total_steps) + '</div>'
        '</div>'
        '<div style="text-align:right;">'
        '<div style="font-size:22px;font-weight:800;color:#6366F1;">' + str(prog_pct) + '%</div>'
        '<div style="font-size:10px;color:#94A3B8;">complete</div>'
        '</div>'
        '</div>'
        # Progress bar track
        '<div style="height:6px;background:#F1F5F9;border-radius:6px;overflow:hidden;">'
        '<div style="height:100%;width:' + str(prog_pct) + '%;'
        'background:linear-gradient(90deg,#6366F1,#8B5CF6);border-radius:6px;'
        'transition:width 0.3s ease;"></div>'
        '</div>'
        # Step dots
        '<div style="display:flex;gap:4px;margin-top:10px;flex-wrap:wrap;">'
        + "".join(
            '<div style="width:' + ('20px' if i + 1 == step_n else '8px') + ';height:8px;border-radius:4px;'
            'background:' + ('#6366F1' if i + 1 <= step_n else '#E2E8F0') + ';'
            'transition:all 0.3s ease;"></div>'
            for i in range(total_steps)
        )
        + '</div>'
        '</div>'
    )
    st.markdown(prog_bar, unsafe_allow_html=True)

    # Current step card
    current_step = next((s for s in TOUR_STEPS if s["step"] == step_n), TOUR_STEPS[0])
    render_tour_step(current_step)

    # Navigation buttons
    nav1, nav2, nav3 = st.columns([1, 2, 1])
    with nav1:
        if step_n > 1:
            if st.button("← Previous", key="tour_prev", use_container_width=True):
                st.session_state["tour_step"] = step_n - 1
                st.rerun()
    with nav2:
        # Jump-to selector
        step_labels = ["Step " + str(s["step"]) + ": " + s["title"] for s in TOUR_STEPS]
        chosen = st.selectbox(
            "Jump to step",
            options=range(1, total_steps + 1),
            format_func=lambda i: step_labels[i - 1],
            index=step_n - 1,
            key="tour_jump",
            label_visibility="collapsed",
        )
        if chosen != step_n:
            st.session_state["tour_step"] = chosen
            st.rerun()
    with nav3:
        if step_n < total_steps:
            if st.button("Next →", key="tour_next", type="primary", use_container_width=True):
                st.session_state["tour_step"] = step_n + 1
                st.rerun()
        else:
            if st.button("Restart Tour ↺", key="tour_restart", use_container_width=True):
                st.session_state["tour_step"] = 1
                st.rerun()

    # All steps overview (collapsed)
    with st.expander("Browse all " + str(total_steps) + " tour steps", expanded=False):
        for s in TOUR_STEPS:
            c = s["color"]
            active = s["step"] == step_n
            border = "2px solid " + c if active else "1px solid #E2E8F0"
            bg     = c + "11" if active else "#FAFAFA"
            row_html = (
                '<div style="background:' + bg + ';border:' + border + ';border-radius:10px;'
                'padding:10px 16px;margin-bottom:6px;display:flex;align-items:center;gap:12px;'
                'cursor:pointer;">'
                '<div style="background:' + c + ';color:#fff;font-size:11px;font-weight:800;'
                'width:26px;height:26px;border-radius:50%;display:flex;align-items:center;'
                'justify-content:center;flex-shrink:0;">' + str(s["step"]) + '</div>'
                '<div style="font-size:12px;font-weight:700;color:#0F172A;">'
                + s["icon"] + " " + s["title"] + '</div>'
                '<div style="font-size:11px;color:#94A3B8;margin-left:auto;">' + s["target"] + '</div>'
                '</div>'
            )
            st.markdown(row_html, unsafe_allow_html=True)
            if st.button("Go to step " + str(s["step"]), key="jump_" + str(s["step"])):
                st.session_state["tour_step"] = s["step"]
                st.rerun()

    st.divider()

    # ══════════════════════════════════════════
    # SECTION B: QUICK REFERENCE
    # ══════════════════════════════════════════
    st.markdown("### Quick Reference")
    qr_cols = st.columns(3)
    quick_ref = [
        ("📁 Upload", "Sidebar → Data Upload\nSet Skip Rows = 8\nCSV from Tally Sales Register"),
        ("🖥️ Header Bar", "DQ Score: data quality %\nAlerts: business rule fires\nLast Run: pipeline timestamp"),
        ("⚙️ Pipeline", "IN → VAL → TRX → AGG\nDropped rows in TRX = normal\nCheck Quarantine for issues"),
        ("✅ DQ Checks", "5 checks per upload\nCompleteness, Consistency\nAnomalies, Duplicates, Dates"),
        ("🔍 Filters", "Dropdown — type to search\nCustomer + Order + Date\nAll charts update live"),
        ("📊 KPIs", "Revenue, Invoices, Avg Invoice\nCustomers, Top-5 Conc.\nConc > 60% = risk"),
        ("🔮 Predictions", "Forecast, Churn Risk\nReorder Dates, Item Trends\nTarget Tracker — set goal"),
        ("🔔 Alerts", "3 rules auto-evaluated\nConcentration, Repeat, Gaps\nAcknowledge to dismiss"),
        ("🚨 Quarantine", "Failed DQ rows shown here\nDownload log as CSV\nReview with Tally operator"),
    ]
    for i, (title, body) in enumerate(quick_ref):
        col = qr_cols[i % 3]
        lines = body.split("\n")
        lines_html = "".join('<div style="margin-bottom:3px;">' + l + '</div>' for l in lines)
        col.markdown(
            '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;'
            'padding:14px 16px;margin-bottom:10px;">'
            '<div style="font-size:12px;font-weight:800;color:#0F172A;margin-bottom:6px;">' + title + '</div>'
            '<div style="font-size:11px;color:#64748B;line-height:1.6;">' + lines_html + '</div>'
            '</div>',
            unsafe_allow_html=True
        )

    st.divider()

    # ══════════════════════════════════════════
    # SECTION C: FULL REFERENCE GUIDE
    # ══════════════════════════════════════════
    st.markdown("### Full Reference Guide")
    sections = [
        ("1. Getting Started", """
**Upload Your Tally CSV**
1. Open the sidebar and go to **Data Upload**
2. Upload one or more `.csv` Tally Sales Register exports
3. Set **Skip Header Rows = 8** (standard Tally format)
4. Pipeline runs automatically — no button press needed

**Tip:** Upload Unit 1 and Unit 2 together — they merge automatically.
"""),
        ("2. System Header", """
The dark navy banner shows pipeline health at a glance:
- **DQ Score** — 0–100% composite data quality. Above 85% = PASS, 50–85% = WARN, below 50% = FAIL
- **Quarantined** — rows that failed quality checks. Open Quarantine tab to review
- **Alerts** — active business rule violations. Open Alerts tab
- **Last Run** — timestamp of the most recent pipeline execution
"""),
        ("3. Pipeline Stages", """
Every upload runs through four stages:

| Stage | Abbrev | What It Does |
|-------|--------|-------------|
| Ingest | IN | Reads raw CSV bytes |
| Validate | VAL | Checks expected columns exist |
| Transform | TRX | Parses rows, extracts items & rates |
| Aggregate | AGG | Builds KPI summary tables |

**Note:** TRX dropping rows is normal — Tally CSVs have header/footer lines that are correctly removed.
"""),
        ("4. Data Quality Engine", """
Five automated checks on every upload:

| Check | Tests | Threshold |
|-------|-------|-----------|
| Completeness | Null % in Date, Customer, Amount | Warn >5%, Fail >20% |
| Consistency | Amount ≈ Qty × Rate (within 1%) | Warn if any mismatch |
| Anomalies | z-score > 3σ | Configurable in sidebar |
| Duplicates | Same Voucher No > once | Warn if any found |
| Date Continuity | Gaps > 7 days | Info only |
"""),
        ("5. Predictions Module", """
Five prediction modules — no external ML libraries needed:

1. **Revenue Forecast** — weighted linear regression on monthly totals with 95% confidence band
2. **Churn Risk** — RFM scoring: Recency (50%) + Frequency (30%) + Revenue (20%). High Risk ≥70
3. **Reorder Predictions** — median inter-order gap per customer → predicted next order date
4. **Product Demand Trends** — monthly revenue slope per product. Growing >+5%/mo
5. **Revenue Target Tracker** — set monthly target, see projected full-month revenue and daily rate needed

Minimum 2–3 months of data recommended for reliable forecasts.
"""),
        ("6. FAQ & Troubleshooting", """
**No data after upload?** → Check Skip Header Rows. Try 4, 6, or 10 if 8 doesn't work.

**TRX drops too many rows?** → Normal for Tally exports. Check Quarantine tab if concerned.

**Duplicate Invoices shows 200+?** → Expected. One Tally invoice = multiple item rows, all sharing the same Voucher No.

**Customer not in filter dropdown?** → Names come directly from Tally Particulars. Check for spelling variants in Raw Data tab.

**Forecast seems off?** → Need 3+ months of history. With fewer months, treat forecast as directional only.

**Data resets on refresh?** → By design — session state only. Re-upload takes under 10 seconds.
"""),
    ]

    for sec_title, sec_body in sections:
        with st.expander(sec_title, expanded=False):
            st.markdown(sec_body)

st.caption("Mangla Sales Intelligence v2 | Pipeline-grade · Observable · Auditable")
