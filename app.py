"""
============================================================
 BANKING OPERATIONS AUDIT AGENT  —  VERSION 2.0
 Streamlit Dashboard
 Lean Six Sigma Green Belt  |  Governance_Guardrails Module
 Framework: DMAIC / TIMWOODS / SR 11-7 / OCC 2011-12
============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import List, Tuple
import random
import io

# ── PAGE CONFIG — must be first Streamlit call ────────────────────────────────
st.set_page_config(
    page_title="Banking Audit Agent V2.0",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main header */
    .main-header {
        background: linear-gradient(135deg, #0f2d5e 0%, #185FA5 100%);
        padding: 1.5rem 2rem;
        border-radius: 10px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .main-header h1 { font-size: 1.6rem; font-weight: 600; margin: 0; }
    .main-header p  { font-size: 0.85rem; opacity: 0.85; margin: 4px 0 0; }

    /* Governance status banner */
    .gov-pass {
        background: #d4edda; border: 1px solid #28a745;
        border-radius: 8px; padding: 0.8rem 1.2rem;
        color: #155724; font-weight: 600; font-size: 1rem;
    }
    .gov-fail {
        background: #f8d7da; border: 1px solid #dc3545;
        border-radius: 8px; padding: 0.8rem 1.2rem;
        color: #721c24; font-weight: 600; font-size: 1rem;
    }

    /* KPI cards */
    .kpi-card {
        background: #f8f9fc;
        border: 1px solid #e0e4ef;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .kpi-label { font-size: 0.75rem; color: #666; text-transform: uppercase;
                 letter-spacing: 0.05em; margin-bottom: 4px; }
    .kpi-value { font-size: 1.8rem; font-weight: 700; }
    .kpi-sub   { font-size: 0.72rem; color: #888; margin-top: 2px; }
    .kpi-red   { color: #c0392b; }
    .kpi-amber { color: #d68910; }
    .kpi-green { color: #1e8449; }
    .kpi-blue  { color: #185FA5; }

    /* Section headings */
    .section-heading {
        font-size: 1rem; font-weight: 600; color: #0f2d5e;
        border-left: 4px solid #185FA5;
        padding-left: 10px; margin: 1.2rem 0 0.8rem;
    }

    /* Bottleneck cards */
    .bn-card {
        border-radius: 10px; padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        border-left: 5px solid;
    }
    .bn-1 { background:#eaf3fb; border-color:#185FA5; }
    .bn-2 { background:#fdf3e3; border-color:#d68910; }
    .bn-3 { background:#fdecea; border-color:#c0392b; }

    /* Finding badges */
    .badge-crit { background:#fdecea; color:#922b21;
                  border-radius:4px; padding:2px 8px;
                  font-size:0.75rem; font-weight:600; }
    .badge-warn { background:#fdf3e3; color:#784212;
                  border-radius:4px; padding:2px 8px;
                  font-size:0.75rem; font-weight:600; }
    .badge-pass { background:#d4edda; color:#1e8449;
                  border-radius:4px; padding:2px 8px;
                  font-size:0.75rem; font-weight:600; }

    /* Sidebar */
    section[data-testid="stSidebar"] { background: #0f2d5e; }
    section[data-testid="stSidebar"] * { color: white !important; }
    section[data-testid="stSidebar"] .stSlider > div > div { background: #185FA5; }

    /* Hide default Streamlit elements */
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# ENGINE — all V2.0 logic (imported from banking_audit_agent_v2.py logic)
# ═══════════════════════════════════════════════════════════════════════════════

TICKET_CATEGORIES = [
    "Account Inquiry", "Fraud Alert",    "Loan Application", "Wire Transfer",
    "Card Dispute",    "KYC / AML Review", "Password Reset", "Branch Complaint",
]
AGENTS   = [f"Agent_{chr(65+i)}" for i in range(8)]
STATUSES = ["Resolved", "Escalated", "Pending", "Closed - No Action"]

MIN_VALID_WAIT_HOURS   = 0.083
MAX_VALID_WAIT_HOURS   = 720.0
MAX_VALID_TOUCHES      = 20
BIAS_ESCALATION_ZSCORE = 1.96
BIAS_MIN_GROUP_SIZE    = 3
HALLUCINATION_FAIL_PCT = 5.0
BIAS_FAIL_COUNT        = 2

AI_AUTOMATION_MAP = {
    "Password Reset"    : ("AWS Lex + Claude chatbot — 95% straight-through processing",
                           "MFA re-enrolment must remain human-supervised"),
    "Account Inquiry"   : ("RAG knowledge agent surfacing real-time account data",
                           "Data access governed by GLBA §501"),
    "Fraud Alert"       : ("XGBoost + graph-feature ML for automated fraud triage",
                           "SR 11-7 independent model validation required"),
    "Loan Application"  : ("Intelligent Document Processing (IDP) for pre-underwriting",
                           "ECOA / Reg B disparate-impact audit mandatory"),
    "Wire Transfer"     : ("RPA + rules engine for SWIFT message pre-validation",
                           "OFAC screening must remain human-in-the-loop"),
    "Card Dispute"      : ("NLP classifier to auto-route dispute reason codes",
                           "Reg E dispute timeline compliance monitoring required"),
    "KYC / AML Review"  : ("Entity-resolution graph screening (e.g., Quantexa)",
                           "BSA/AML model validated annually"),
    "Branch Complaint"  : ("BERT sentiment pipeline for CX priority triage",
                           "CFPB Regulation X complaint retention applies"),
}
DEFAULT_FIX = ("Process mining (e.g., Celonis) to identify root cause",
               "Change-management sign-off required")


@dataclass
class HallucinationFinding:
    ticket_id: str; field: str; value: float; rule: str; severity: str

@dataclass
class BiasFinding:
    dimension: str; group_a: str; group_b: str
    rate_a: float; rate_b: float; z_score: float
    severity: str; note: str

@dataclass
class GovernanceReport:
    hallucination_findings : List[HallucinationFinding] = field(default_factory=list)
    bias_findings          : List[BiasFinding]          = field(default_factory=list)
    hallucination_rate_pct : float = 0.0
    biased_dimensions      : int   = 0
    overall_status         : str   = "PASS"
    fail_reasons           : List[str] = field(default_factory=list)


@st.cache_data
def generate_and_run(n_tickets, sla_hours, rework_threshold,
                     wait_sla_factor, dup_window, seed):
    """Cached: re-runs only when sidebar parameters change."""
    random.seed(seed)
    np.random.seed(seed)

    # ── Generate tickets ──────────────────────────────────────────────────────
    base_time = datetime(2024, 1, 1, 8, 0, 0)
    rows = []
    for i in range(n_tickets):
        wait_hours  = round(np.random.lognormal(mean=2.8, sigma=0.9), 1)
        touch_count = int(np.random.poisson(lam=2.1)) + 1
        category    = random.choice(TICKET_CATEGORIES)
        agent       = random.choice(AGENTS)
        status      = random.choices(
            STATUSES, weights=[0.50, 0.25, 0.15, 0.10], k=1)[0]
        account_id  = f"ACC-{random.randint(100, 120)}"
        created_at  = base_time + timedelta(
            days=random.randint(0, 89), hours=random.randint(0, 7))
        rows.append({
            "ticket_id"  : f"TKT-{1000+i}",
            "account_id" : account_id,
            "category"   : category,
            "agent"      : agent,
            "status"     : status,
            "created_at" : created_at,
            "resolved_at": created_at + timedelta(hours=wait_hours),
            "wait_hours" : wait_hours,
            "touch_count": touch_count,
            "notes"      : random.choice([
                "Re-opened after initial close",
                "Transferred between departments twice",
                "Customer called back; same issue",
                "System timeout during processing",
                "Awaiting compliance sign-off",
                "Resolved on first contact",
                "Manual data entry required",
                "Duplicate of earlier ticket", "",
            ]),
        })
    df = pd.DataFrame(rows)
    df.sort_values("created_at", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Waste flags ───────────────────────────────────────────────────────────
    df = df.copy()
    df["is_rework"]    = df["touch_count"] > rework_threshold
    df["is_long_wait"] = df["wait_hours"]  > (sla_hours * wait_sla_factor)

    s = df.sort_values(["account_id","created_at"]).copy()
    s["_prev"] = s.groupby("account_id")["created_at"].shift(1)
    s["_dm"]   = (s["created_at"]-s["_prev"]).dt.total_seconds().div(60).fillna(999)
    df["is_duplicate_touch"] = (s["_dm"] < dup_window).reindex(df.index).fillna(False)

    df["has_waste"]  = df["is_rework"] | df["is_long_wait"] | df["is_duplicate_touch"]
    df["waste_type"] = np.select(
        [df["is_rework"], df["is_long_wait"], df["is_duplicate_touch"]],
        ["Rework", "Long Wait", "Duplicate Touch"], default="None")

    # ── KPIs ──────────────────────────────────────────────────────────────────
    total       = len(df)
    total_waste = int(df["has_waste"].sum())
    dpmo        = round((total_waste / (total * 3)) * 1_000_000, 0)
    sigma_level = 1.0
    for d, s in [(3.4,6),(233,5),(6210,4),(66807,3),(308537,2),(690000,1)]:
        if dpmo <= d: sigma_level = s; break
    kpis = {
        "total_tickets"     : total,
        "total_waste_flags" : total_waste,
        "defect_rate_pct"   : round(total_waste / total * 100, 1),
        "dpmo"              : int(dpmo),
        "sigma_level"       : sigma_level,
        "avg_cycle_time_h"  : round(df["wait_hours"].mean(), 1),
        "sla_breach_pct"    : round((df["wait_hours"] > sla_hours).sum() / total * 100, 1),
        "first_contact_pct" : round((df["touch_count"] <= 1).sum() / total * 100, 1),
    }

    # ── Bottlenecks ───────────────────────────────────────────────────────────
    agg = (df.groupby("category")
             .agg(ticket_count=("ticket_id","count"), waste_count=("has_waste","sum"),
                  avg_wait_hours=("wait_hours","mean"), avg_touches=("touch_count","mean"))
             .reset_index())
    agg["waste_rate_pct"] = (agg["waste_count"] / agg["ticket_count"] * 100).round(1)
    agg["avg_wait_hours"] = agg["avg_wait_hours"].round(1)
    agg["avg_touches"]    = agg["avg_touches"].round(2)
    bottlenecks = agg.sort_values("waste_rate_pct", ascending=False).head(3).reset_index(drop=True)

    # ── Governance 4A ─────────────────────────────────────────────────────────
    hall = []
    for _, row in df.iterrows():
        tid = row["ticket_id"]
        if row["wait_hours"] < MIN_VALID_WAIT_HOURS:
            hall.append(HallucinationFinding(tid,"wait_hours",row["wait_hours"],
                "R1: wait < 5 min — physically impossible","CRITICAL"))
        if row["wait_hours"] > MAX_VALID_WAIT_HOURS:
            hall.append(HallucinationFinding(tid,"wait_hours",row["wait_hours"],
                "R2: wait > 720h — stale/ghost record","WARNING"))
        if row["touch_count"] > MAX_VALID_TOUCHES:
            hall.append(HallucinationFinding(tid,"touch_count",row["touch_count"],
                "R3: touches > 20 — CRM loop / duplicate logging","CRITICAL"))
        if row["touch_count"] < 1:
            hall.append(HallucinationFinding(tid,"touch_count",row["touch_count"],
                "R4: touches < 1 — ghost record","CRITICAL"))
        if pd.notna(row["resolved_at"]) and row["resolved_at"] < row["created_at"]:
            hall.append(HallucinationFinding(tid,"resolved_at",0.0,
                "R5: resolved_at < created_at — temporal paradox","CRITICAL"))

    hall_rate = round(len(hall) / total * 100, 1)

    # ── Governance 4B ─────────────────────────────────────────────────────────
    def z_test(nA, xA, nB, xB):
        if not nA or not nB: return 0.0
        pA, pB = xA/nA, xB/nB
        pp = (xA+xB)/(nA+nB)
        se = np.sqrt(pp*(1-pp)*(1/nA+1/nB))
        return abs((pA-pB)/se) if se else 0.0

    bias, biased_dims = [], set()
    df["is_escalated"] = (df["status"] == "Escalated").astype(int)
    tot_n, tot_x = total, int(df["is_escalated"].sum())

    for dim in ("agent","category"):
        grps = df.groupby(dim)["is_escalated"].agg(["count","sum"]).reset_index()
        grps.columns = [dim,"n","x"]
        for _, r in grps.iterrows():
            n_g, x_g = int(r["n"]), int(r["x"])
            if n_g < BIAS_MIN_GROUP_SIZE: continue
            z = z_test(n_g, x_g, tot_n-n_g, tot_x-x_g)
            if z >= BIAS_ESCALATION_ZSCORE:
                rA = round(x_g/n_g, 3)
                rB = round((tot_x-x_g)/(tot_n-n_g), 3) if (tot_n-n_g) else 0.0
                sev = "CRITICAL" if z >= 2.576 else "WARNING"
                bias.append(BiasFinding(
                    dimension=dim, group_a=str(r[dim]), group_b="rest of population",
                    rate_a=rA, rate_b=rB, z_score=round(z,2), severity=sev,
                    note=f"{r[dim]} escalation {rA*100:.1f}% vs pop {rB*100:.1f}% | z={z:.2f}"
                ))
                biased_dims.add(dim)

    gov = GovernanceReport(
        hallucination_findings=hall, bias_findings=bias,
        hallucination_rate_pct=hall_rate, biased_dimensions=len(biased_dims))
    if hall_rate > HALLUCINATION_FAIL_PCT:
        gov.overall_status = "FAIL"
        gov.fail_reasons.append(
            f"Hallucination rate {hall_rate}% exceeds {HALLUCINATION_FAIL_PCT}% threshold")
    if len(biased_dims) >= BIAS_FAIL_COUNT:
        gov.overall_status = "FAIL"
        gov.fail_reasons.append(
            f"Significant bias across {len(biased_dims)} dimension(s)")

    return df, kpis, bottlenecks, gov


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — controls
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Audit Parameters")
    st.markdown("---")

    n_tickets = st.slider("Number of tickets", 20, 200, 50, 10)
    sla_hours = st.slider("SLA threshold (hours)", 8, 72, 24, 4)
    rework_threshold = st.slider("Rework threshold (touches)", 1, 5, 2)
    wait_sla_factor  = st.slider("Long wait multiplier (× SLA)", 1.0, 3.0, 1.5, 0.1)
    dup_window       = st.slider("Duplicate window (minutes)", 10, 120, 30, 5)
    seed             = st.number_input("Random seed", 0, 999, 42)

    st.markdown("---")
    st.markdown("### 📋 About")
    st.markdown("""
**Framework:** Lean Six Sigma DMAIC  
**Waste taxonomy:** TIMWOODS  
**Governance:** SR 11-7 / OCC 2011-12  
**Version:** 2.0  

*Adjust parameters above to re-run the full audit instantly.*
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# RUN ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

df, kpis, bottlenecks, gov = generate_and_run(
    n_tickets, sla_hours, rework_threshold,
    wait_sla_factor, dup_window, int(seed)
)


# ═══════════════════════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
  <h1>🏦 Banking Operations Audit Agent &nbsp;·&nbsp; Version 2.0</h1>
  <p>Lean Six Sigma DMAIC &nbsp;·&nbsp; Governance_Guardrails Module &nbsp;·&nbsp; SR 11-7 / OCC 2011-12 &nbsp;·&nbsp; MIT AI Business Strategy Framework</p>
</div>
""", unsafe_allow_html=True)

# Governance banner — most prominent element on the page
if gov.overall_status == "PASS":
    st.markdown(
        '✅ &nbsp;<strong>GOVERNANCE STATUS: PASS</strong> &nbsp;—&nbsp; '
        'All data integrity and bias checks cleared. Safe to proceed to SR 11-7 model validation.',
        unsafe_allow_html=True)
    st.success(" ")
else:
    reasons_html = " &nbsp;|&nbsp; ".join(gov.fail_reasons)
    st.markdown(
        f'🚨 &nbsp;<strong>GOVERNANCE STATUS: FAIL</strong> &nbsp;—&nbsp; {reasons_html}. '
        f'Deployment blocked pending remediation.',
        unsafe_allow_html=True)
    st.error(" ")


# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "§1 Process Scorecard",
    "§2 Bottlenecks",
    "§3 AI Recommendations",
    "§4 Governance Guardrails",
    "§5 Data & Exports",
])


# ── TAB 1: SCORECARD ─────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-heading">Process Health Scorecard</div>',
                unsafe_allow_html=True)

    c1,c2,c3,c4 = st.columns(4)
    with c1:
        st.metric("Total Tickets", kpis["total_tickets"])
        st.metric("Waste-Flagged", kpis["total_waste_flags"],
                  delta=f"{kpis['defect_rate_pct']}% defect rate",
                  delta_color="inverse")
    with c2:
        st.metric("DPMO", f"{kpis['dpmo']:,}")
        st.metric("Sigma Level", f"{kpis['sigma_level']}σ",
                  delta="Below 3σ target" if kpis["sigma_level"] < 3 else "At/Above target",
                  delta_color="inverse" if kpis["sigma_level"] < 3 else "normal")
    with c3:
        st.metric("Avg Cycle Time", f"{kpis['avg_cycle_time_h']}h",
                  delta=f"SLA = {sla_hours}h",
                  delta_color="inverse" if kpis["avg_cycle_time_h"] > sla_hours else "normal")
        st.metric("SLA Breach Rate", f"{kpis['sla_breach_pct']}%",
                  delta_color="inverse")
    with c4:
        st.metric("First Contact Res.", f"{kpis['first_contact_pct']}%")
        st.metric("Overall Defect Rate", f"{kpis['defect_rate_pct']}%",
                  delta_color="inverse")

    st.markdown("---")

    # Sigma gauge
    st.markdown('<div class="section-heading">Sigma Level Gauge</div>',
                unsafe_allow_html=True)
    sigma_pct = (kpis["sigma_level"] - 1) / 5 * 100
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=kpis["sigma_level"],
        title={"text": "Estimated Sigma Level (Motorola +1.5σ shift)", "font":{"size":14}},
        gauge={
            "axis": {"range":[1,6], "tickvals":[1,2,3,4,5,6]},
            "bar":  {"color": "#185FA5", "thickness": 0.25},
            "steps":[
                {"range":[1,2], "color":"#f5c6cb"},
                {"range":[2,3], "color":"#ffeeba"},
                {"range":[3,4], "color":"#d4edda"},
                {"range":[4,6], "color":"#cce5ff"},
            ],
            "threshold":{"line":{"color":"#0f2d5e","width":3},"value":3},
        },
        number={"suffix":"σ","font":{"size":36}},
    ))
    fig_gauge.update_layout(height=260, margin=dict(t=40,b=0,l=20,r=20))
    st.plotly_chart(fig_gauge, use_container_width=True)

    # Waste breakdown chart
    st.markdown('<div class="section-heading">Waste Flags by Category</div>',
                unsafe_allow_html=True)
    cat_agg = (df.groupby("category")["has_waste"].sum()
                 .reset_index().rename(columns={"has_waste":"waste_count"})
                 .sort_values("waste_count", ascending=True))
    fig_bar = px.bar(
        cat_agg, x="waste_count", y="category", orientation="h",
        color="waste_count",
        color_continuous_scale=["#aecde8","#185FA5","#0f2d5e"],
        labels={"waste_count":"Waste-flagged tickets","category":"Category"},
    )
    fig_bar.update_layout(height=320, margin=dict(t=10,b=10,l=10,r=10),
                          coloraxis_showscale=False,
                          plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_bar, use_container_width=True)

    # Waste type pie
    st.markdown('<div class="section-heading">Waste Type Distribution</div>',
                unsafe_allow_html=True)
    wt_counts = df[df["has_waste"]]["waste_type"].value_counts().reset_index()
    wt_counts.columns = ["waste_type","count"]
    fig_pie = px.pie(wt_counts, names="waste_type", values="count",
                     color_discrete_sequence=["#185FA5","#d68910","#c0392b"],
                     hole=0.4)
    fig_pie.update_layout(height=300, margin=dict(t=10,b=10,l=10,r=10),
                          paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_pie, use_container_width=True)


# ── TAB 2: BOTTLENECKS ────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-heading">Top 3 Bottlenecks — DMAIC Analyse Phase</div>',
                unsafe_allow_html=True)

    colors = ["bn-1","bn-2","bn-3"]
    icons  = ["🥇","🥈","🥉"]

    for i, row in bottlenecks.iterrows():
        cat = row["category"]
        wt  = ("Defects/Rework (TIMWOODS-D)" if row["avg_touches"] > rework_threshold else
               "Waiting (TIMWOODS-W)"         if row["avg_wait_hours"] > sla_hours * wait_sla_factor else
               "Motion/Transport (TIMWOODS-T)")
        c_left, c_right = st.columns([2,1])
        with c_left:
            st.markdown(f"""
            <div class="bn-card {colors[i]}">
              <strong>{icons[i]} {cat.upper()}</strong><br>
              <span style="font-size:0.85rem">
                <b>Waste Rate:</b> {row['waste_rate_pct']}%
                ({int(row['waste_count'])}/{int(row['ticket_count'])} tickets) &nbsp;|&nbsp;
                <b>Avg Wait:</b> {row['avg_wait_hours']}h &nbsp;|&nbsp;
                <b>Avg Touches:</b> {row['avg_touches']}<br>
                <b>TIMWOODS Class:</b> {wt}
              </span>
            </div>""", unsafe_allow_html=True)
        with c_right:
            # Mini bar showing waste rate vs 100%
            fig_mini = go.Figure(go.Bar(
                x=[row["waste_rate_pct"], 100 - row["waste_rate_pct"]],
                y=[""], orientation="h",
                marker_color=["#c0392b","#e8ecf0"],
                text=[f"{row['waste_rate_pct']}%",""],
                textposition="inside", textfont={"color":"white","size":13},
            ))
            fig_mini.update_layout(
                height=60, margin=dict(t=0,b=0,l=0,r=0),
                barmode="stack", showlegend=False,
                xaxis={"visible":False}, yaxis={"visible":False},
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_mini, use_container_width=True)

    # Comparative waste rate chart
    st.markdown("---")
    st.markdown('<div class="section-heading">All Categories — Waste Rate Comparison</div>',
                unsafe_allow_html=True)
    all_agg = (df.groupby("category")
                 .agg(ticket_count=("ticket_id","count"), waste_count=("has_waste","sum"))
                 .reset_index())
    all_agg["waste_rate_pct"] = (all_agg["waste_count"]/all_agg["ticket_count"]*100).round(1)
    all_agg = all_agg.sort_values("waste_rate_pct", ascending=False)

    fig_all = px.bar(all_agg, x="category", y="waste_rate_pct",
                     color="waste_rate_pct",
                     color_continuous_scale=["#aecde8","#185FA5","#c0392b"],
                     labels={"waste_rate_pct":"Waste Rate (%)","category":"Category"},
                     text="waste_rate_pct")
    fig_all.update_traces(texttemplate="%{text}%", textposition="outside")
    fig_all.add_hline(y=50, line_dash="dash", line_color="#c0392b",
                      annotation_text="50% reference", annotation_position="top right")
    fig_all.update_layout(height=380, coloraxis_showscale=False,
                          plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)",
                          margin=dict(t=30,b=10))
    st.plotly_chart(fig_all, use_container_width=True)


# ── TAB 3: AI RECOMMENDATIONS ─────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-heading">AI Automation Recommendations — MIT AI Business Strategy Framework</div>',
                unsafe_allow_html=True)
    st.caption("Recommendations are prioritised by waste rate. Each includes an implementation note and governance guardrail.")

    for i, row in bottlenecks.iterrows():
        cat = row["category"]
        fix, gov_note = AI_AUTOMATION_MAP.get(cat, DEFAULT_FIX)
        with st.expander(f"{['🥇','🥈','🥉'][i]}  {cat}  —  {row['waste_rate_pct']}% waste rate", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**🤖 AI Recommendation**")
                st.info(fix)
            with c2:
                st.markdown("**⚖️ Governance Guardrail**")
                st.warning(gov_note)
            st.markdown(
                f"**Expected impact:** Targeting this bottleneck could reduce waste-flagged tickets "
                f"in this category by an estimated 60–80%, improving sigma level by ~0.3–0.5σ.")

    st.markdown("---")
    st.markdown("**Implementation Roadmap**")
    roadmap = pd.DataFrame({
        "Priority": [1,2,3],
        "Category": [r["category"] for _,r in bottlenecks.iterrows()],
        "Waste Rate": [f"{r['waste_rate_pct']}%" for _,r in bottlenecks.iterrows()],
        "Recommended AI": [AI_AUTOMATION_MAP.get(r["category"], DEFAULT_FIX)[0]
                           for _,r in bottlenecks.iterrows()],
        "Governance Req.": [AI_AUTOMATION_MAP.get(r["category"], DEFAULT_FIX)[1]
                            for _,r in bottlenecks.iterrows()],
    })
    st.dataframe(roadmap, use_container_width=True, hide_index=True)


# ── TAB 4: GOVERNANCE GUARDRAILS ─────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-heading">§4A — Data Integrity / Hallucination Check</div>',
                unsafe_allow_html=True)

    h_crit = sum(1 for f in gov.hallucination_findings if f.severity=="CRITICAL")
    h_warn = sum(1 for f in gov.hallucination_findings if f.severity=="WARNING")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Records Flagged", len(gov.hallucination_findings))
    c2.metric("Hallucination Rate", f"{gov.hallucination_rate_pct}%",
              delta=f"Threshold: {HALLUCINATION_FAIL_PCT}%",
              delta_color="inverse" if gov.hallucination_rate_pct > HALLUCINATION_FAIL_PCT else "off")
    c3.metric("Critical Findings", h_crit)
    c4.metric("Warning Findings",  h_warn)

    if gov.hallucination_findings:
        hall_df = pd.DataFrame([{
            "Ticket ID": f.ticket_id, "Field": f.field,
            "Value": f.value, "Severity": f.severity, "Rule": f.rule,
        } for f in gov.hallucination_findings])
        st.dataframe(hall_df, use_container_width=True, hide_index=True)
    else:
        st.success("✅ No data integrity violations detected. All records pass hallucination checks.")

    st.markdown("**Rules applied (SR 11-7 data quality assertions):**")
    rules = [
        ("R1","wait_hours < 0.083h","CRITICAL","Physically impossible — sub-5-minute resolution"),
        ("R2","wait_hours > 720h",  "WARNING", "Stale/ghost record — 30-day open ticket"),
        ("R3","touch_count > 20",   "CRITICAL","CRM loop or duplicate event logging"),
        ("R4","touch_count < 1",    "CRITICAL","Ghost record — ticket never worked"),
        ("R5","resolved_at < created_at","CRITICAL","Temporal paradox — ETL/timezone defect"),
    ]
    rules_df = pd.DataFrame(rules, columns=["Rule","Condition","Severity","Description"])
    st.dataframe(rules_df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown('<div class="section-heading">§4B — Bias & Disparity Analysis (Z-test, α = 0.05)</div>',
                unsafe_allow_html=True)

    b_crit = sum(1 for f in gov.bias_findings if f.severity=="CRITICAL")
    b_warn = sum(1 for f in gov.bias_findings if f.severity=="WARNING")

    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Biased Dimensions", gov.biased_dimensions,
              delta=f"Threshold: {BIAS_FAIL_COUNT} = FAIL",
              delta_color="inverse" if gov.biased_dimensions >= BIAS_FAIL_COUNT else "off")
    c2.metric("Total Bias Findings", len(gov.bias_findings))
    c3.metric("Critical", b_crit)
    c4.metric("Warning",  b_warn)

    if gov.bias_findings:
        bias_df = pd.DataFrame([{
            "Dimension": f.dimension, "Group": f.group_a,
            "Group Rate": f"{f.rate_a*100:.1f}%",
            "Population Rate": f"{f.rate_b*100:.1f}%",
            "Z-Score": f.z_score, "Severity": f.severity,
        } for f in gov.bias_findings])
        st.dataframe(bias_df, use_container_width=True, hide_index=True)
        st.warning("⚖️ Flagged groups require ECOA / Reg B disparate-impact review before AI deployment.")
    else:
        st.success("✅ No statistically significant escalation disparities detected across agents or categories.")

    # Escalation rate chart
    st.markdown("---")
    st.markdown('<div class="section-heading">Escalation Rate by Agent</div>',
                unsafe_allow_html=True)
    df["is_escalated"] = (df["status"] == "Escalated").astype(int)
    esc_by_agent = (df.groupby("agent")["is_escalated"]
                      .agg(["mean","count"]).reset_index()
                      .rename(columns={"mean":"esc_rate","count":"n"}))
    esc_by_agent["esc_rate_pct"] = (esc_by_agent["esc_rate"]*100).round(1)
    overall_esc = round(df["is_escalated"].mean()*100, 1)

    fig_esc = px.bar(esc_by_agent.sort_values("esc_rate_pct", ascending=False),
                     x="agent", y="esc_rate_pct",
                     color="esc_rate_pct",
                     color_continuous_scale=["#d4edda","#ffeeba","#f8d7da"],
                     text="esc_rate_pct",
                     labels={"esc_rate_pct":"Escalation Rate (%)","agent":"Agent"})
    fig_esc.update_traces(texttemplate="%{text}%", textposition="outside")
    fig_esc.add_hline(y=overall_esc, line_dash="dash", line_color="#185FA5",
                      annotation_text=f"Overall avg {overall_esc}%",
                      annotation_position="top right")
    fig_esc.update_layout(height=340, coloraxis_showscale=False,
                          plot_bgcolor="rgba(0,0,0,0)",
                          paper_bgcolor="rgba(0,0,0,0)",
                          margin=dict(t=30,b=10))
    st.plotly_chart(fig_esc, use_container_width=True)

    # Governance footnotes
    if gov.fail_reasons:
        st.error("🚨 GOVERNANCE FAIL — The following issues must be remediated:")
        for r in gov.fail_reasons:
            st.markdown(f"- ✗ {r}")


# ── TAB 5: DATA & EXPORTS ─────────────────────────────────────────────────────
with tab5:
    st.markdown('<div class="section-heading">Full Ticket Dataset</div>',
                unsafe_allow_html=True)

    # Filters
    fc1, fc2, fc3 = st.columns(3)
    filter_cat    = fc1.multiselect("Category", TICKET_CATEGORIES, default=TICKET_CATEGORIES)
    filter_waste  = fc2.selectbox("Waste flag", ["All","Waste only","Clean only"])
    filter_status = fc3.multiselect("Status", STATUSES, default=STATUSES)

    display_df = df[df["category"].isin(filter_cat) & df["status"].isin(filter_status)].copy()
    if filter_waste == "Waste only":   display_df = display_df[display_df["has_waste"]]
    elif filter_waste == "Clean only": display_df = display_df[~display_df["has_waste"]]
    display_df = display_df.drop(columns=["is_escalated"], errors="ignore")

    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.caption(f"Showing {len(display_df)} of {len(df)} tickets")

    # Downloads
    st.markdown("---")
    st.markdown('<div class="section-heading">Download CSV Exports</div>',
                unsafe_allow_html=True)

    export_df = df.drop(columns=["is_escalated"], errors="ignore")
    hall_export = pd.DataFrame([{
        "ticket_id":f.ticket_id,"field":f.field,"value":f.value,
        "rule":f.rule,"severity":f.severity
    } for f in gov.hallucination_findings]) if gov.hallucination_findings else \
        pd.DataFrame(columns=["ticket_id","field","value","rule","severity"])

    bias_export = pd.DataFrame([{
        "dimension":f.dimension,"group":f.group_a,"rate":f.rate_a,
        "z_score":f.z_score,"severity":f.severity,"note":f.note
    } for f in gov.bias_findings]) if gov.bias_findings else \
        pd.DataFrame(columns=["dimension","group","rate","z_score","severity","note"])

    d1,d2,d3,d4 = st.columns(4)
    d1.download_button("⬇ Tickets (flagged)",
        to_csv_bytes(export_df), "v2_audit_tickets_flagged.csv", "text/csv")
    d2.download_button("⬇ Bottlenecks",
        to_csv_bytes(bottlenecks), "v2_audit_bottlenecks.csv", "text/csv")
    d3.download_button("⬇ Hallucinations",
        to_csv_bytes(hall_export), "v2_gov_hallucinations.csv", "text/csv")
    d4.download_button("⬇ Bias Findings",
        to_csv_bytes(bias_export), "v2_gov_bias_findings.csv", "text/csv")

    st.markdown("---")
    st.markdown('<div class="section-heading">§5 Compliance & Governance Footnotes</div>',
                unsafe_allow_html=True)
    footnotes = [
        "Model Risk artifact — retain per JPMC RRS Category 7.",
        "All AI recommendations require SR 11-7 / OCC 2011-12 model validation prior to production.",
        "No PII processed. Dataset is synthetic. Output is deterministic via random seed.",
        "Tier-1 AI implementations (Fraud, AML, Lending) require Enterprise AI Governance Committee sign-off.",
        "A FAIL governance status must block production deployment pending full remediation.",
        "Re-run agent after data cleansing; archive both run outputs for audit trail comparison.",
    ]
    for i, note in enumerate(footnotes, 1):
        st.markdown(f"**{i}.** {note}")
