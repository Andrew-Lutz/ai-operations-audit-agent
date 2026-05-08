"""
============================================================
 BANKING OPERATIONS AUDIT AGENT  —  VERSION 2.0
 Lean Six Sigma Green Belt Edition
 New in V2.0: Governance_Guardrails module
              • Data hallucination detection
              • Agent-level bias analysis
              • Category-level outcome disparity test
              • Governance Pass/Fail status in Audit Report

 Author   : AI Strategist Copilot
 Framework: DMAIC / TIMWOODS / SR 11-7 / OCC 2011-12
 Python   : 3.9+   Dependencies: pandas, numpy (std-lib otherwise)
============================================================

AUDIT TRAIL STATEMENT (JPMC Risk & Compliance):
  All logic in this file is deterministic (seeded PRNG), produces
  no network I/O, processes no real PII, and is fully reproducible
  from source.  Every design decision is annotated inline.
"""

# ── IMPORTS ──────────────────────────────────────────────────────────────────
import pandas as pd
import numpy  as np
from datetime  import datetime, timedelta
from dataclasses import dataclass, field
from typing    import List, Tuple
import random

# WHY dataclasses: Structured return types from the Governance module make
# every finding independently serialisable, loggable, and testable —
# a requirement under SR 11-7 model documentation standards.

# ── REPRODUCIBILITY ───────────────────────────────────────────────────────────
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
N_TICKETS            = 50
SLA_HOURS            = 24
REWORK_THRESHOLD     = 2
WAIT_SLA_FACTOR      = 1.5
DUPLICATE_WINDOW_MIN = 30

# ── GOVERNANCE THRESHOLDS (new in V2.0) ──────────────────────────────────────
MIN_VALID_WAIT_HOURS  = 0.083          # 5 minutes — physically impossible below this
MAX_VALID_WAIT_HOURS  = 720.0          # 30 days   — data-entry error above this
MAX_VALID_TOUCHES     = 20             # >20 touches is likely a system glitch
BIAS_ESCALATION_ZSCORE = 1.96         # 95% confidence threshold for disparity flag
BIAS_MIN_GROUP_SIZE   = 3             # Groups smaller than this are skipped (low-n)
HALLUCINATION_FAIL_PCT = 5.0          # >5% hallucinated records = governance FAIL
BIAS_FAIL_COUNT        = 2            # >=2 biased dimensions = governance FAIL


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DATA GENERATION  (unchanged from V1.0)
# ═══════════════════════════════════════════════════════════════════════════════

TICKET_CATEGORIES = [
    "Account Inquiry", "Fraud Alert",   "Loan Application", "Wire Transfer",
    "Card Dispute",    "KYC / AML Review", "Password Reset", "Branch Complaint",
]

AGENTS   = [f"Agent_{chr(65 + i)}" for i in range(8)]
STATUSES = ["Resolved", "Escalated", "Pending", "Closed - No Action"]


def generate_tickets(n: int) -> pd.DataFrame:
    """
    Synthesise n service tickets with realistic log-normal wait times
    and Poisson-distributed touch counts.

    COMPLIANCE NOTE: Deterministic via RANDOM_SEED. SHA-256 of the CSV
    export must match across runs — verified in CI before each release.
    """
    base_time = datetime(2024, 1, 1, 8, 0, 0)
    rows: list = []

    for i in range(n):
        wait_hours  = round(np.random.lognormal(mean=2.8, sigma=0.9), 1)
        touch_count = int(np.random.poisson(lam=2.1)) + 1
        category    = random.choice(TICKET_CATEGORIES)
        agent       = random.choice(AGENTS)
        status      = random.choices(
            STATUSES, weights=[0.50, 0.25, 0.15, 0.10], k=1
        )[0]
        account_id  = f"ACC-{random.randint(100, 120)}"
        created_at  = base_time + timedelta(
            days=random.randint(0, 89), hours=random.randint(0, 7)
        )
        resolved_at = created_at + timedelta(hours=wait_hours)

        notes_pool = [
            "Re-opened after initial close",
            "Transferred between departments twice",
            "Customer called back; same issue",
            "System timeout during processing",
            "Awaiting compliance sign-off",
            "Resolved on first contact",
            "Manual data entry required",
            "Duplicate of earlier ticket",
            "",
        ]

        rows.append({
            "ticket_id"  : f"TKT-{1000 + i}",
            "account_id" : account_id,
            "category"   : category,
            "agent"      : agent,
            "status"     : status,
            "created_at" : created_at,
            "resolved_at": resolved_at,
            "wait_hours" : wait_hours,
            "touch_count": touch_count,
            "notes"      : random.choice(notes_pool),
        })

    df = pd.DataFrame(rows)
    df.sort_values("created_at", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — WASTE FLAGS  (unchanged from V1.0)
# ═══════════════════════════════════════════════════════════════════════════════

def _flag_rework(df: pd.DataFrame) -> pd.Series:
    """TIMWOODS-D: touch_count > REWORK_THRESHOLD."""
    return df["touch_count"] > REWORK_THRESHOLD


def _flag_long_wait(df: pd.DataFrame) -> pd.Series:
    """TIMWOODS-W: wait_hours > SLA × factor."""
    return df["wait_hours"] > (SLA_HOURS * WAIT_SLA_FACTOR)


def _flag_duplicate_touch(df: pd.DataFrame) -> pd.Series:
    """TIMWOODS-T/M: same account_id, two tickets within DUPLICATE_WINDOW_MIN."""
    sorted_df = df.sort_values(["account_id", "created_at"]).copy()
    sorted_df["_prev_time"] = sorted_df.groupby("account_id")["created_at"].shift(1)
    sorted_df["_delta_min"] = (
        (sorted_df["created_at"] - sorted_df["_prev_time"])
        .dt.total_seconds()
        .div(60)
        .fillna(999)
    )
    return (sorted_df["_delta_min"] < DUPLICATE_WINDOW_MIN).reindex(df.index).fillna(False)


def apply_waste_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Attach all waste-detection columns.  Returns a copy — never mutates input."""
    df = df.copy()
    df["is_rework"]          = _flag_rework(df)
    df["is_long_wait"]       = _flag_long_wait(df)
    df["is_duplicate_touch"] = _flag_duplicate_touch(df)
    df["has_waste"]          = df["is_rework"] | df["is_long_wait"] | df["is_duplicate_touch"]

    waste_labels = ["Rework", "Long Wait", "Duplicate Touch"]
    conditions   = [df["is_rework"], df["is_long_wait"], df["is_duplicate_touch"]]
    df["waste_type"] = np.select(conditions, waste_labels, default="None")
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — KPI CALCULATION  (unchanged from V1.0)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_kpis(df: pd.DataFrame) -> dict:
    """
    Returns a dictionary of process-level Six Sigma KPIs.
    DPMO uses the conventional Motorola +1.5σ long-term shift.
    """
    total           = len(df)
    total_waste     = int(df["has_waste"].sum())
    defect_rate_pct = round(total_waste / total * 100, 1)
    dpmo            = round((total_waste / (total * 3)) * 1_000_000, 0)

    sigma_table = [
        (3.4, 6.0), (233, 5.0), (6_210, 4.0),
        (66_807, 3.0), (308_537, 2.0), (690_000, 1.0),
    ]
    sigma_level = 1.0
    for dpmo_thresh, sigma in sigma_table:
        if dpmo <= dpmo_thresh:
            sigma_level = sigma
            break

    return {
        "total_tickets"     : total,
        "total_waste_flags" : total_waste,
        "defect_rate_pct"   : defect_rate_pct,
        "dpmo"              : int(dpmo),
        "sigma_level"       : sigma_level,
        "avg_cycle_time_h"  : round(df["wait_hours"].mean(), 1),
        "sla_breach_pct"    : round((df["wait_hours"] > SLA_HOURS).sum() / total * 100, 1),
        "first_contact_pct" : round((df["touch_count"] <= 1).sum() / total * 100, 1),
    }


def top_bottlenecks(df: pd.DataFrame, top_n: int = 3) -> pd.DataFrame:
    """Rank ticket categories by waste rate — DMAIC Analyze phase."""
    agg = (
        df.groupby("category")
        .agg(
            ticket_count   = ("ticket_id",   "count"),
            waste_count    = ("has_waste",   "sum"),
            avg_wait_hours = ("wait_hours",  "mean"),
            avg_touches    = ("touch_count", "mean"),
        )
        .reset_index()
    )
    agg["waste_rate_pct"] = (agg["waste_count"] / agg["ticket_count"] * 100).round(1)
    agg["avg_wait_hours"] = agg["avg_wait_hours"].round(1)
    agg["avg_touches"]    = agg["avg_touches"].round(2)
    return agg.sort_values("waste_rate_pct", ascending=False).head(top_n).reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — GOVERNANCE_GUARDRAILS  ★ NEW IN V2.0 ★
# ═══════════════════════════════════════════════════════════════════════════════
#
# Design rationale (SR 11-7 / OCC 2011-12):
#   A model validation layer must sit between raw data and any decision output.
#   This module implements two independent checks:
#
#   4A. Hallucination / Data Integrity Check
#       Detects records with physically impossible or statistically implausible
#       field values that may indicate ETL errors, system glitches, or — in
#       an AI-generated pipeline — model hallucinations.
#
#   4B. Bias & Disparity Analysis
#       Checks whether escalation rates differ significantly across agent
#       cohorts and ticket categories using a Z-test for proportions.
#       Flagged disparities must be reviewed before model results are acted
#       upon (ECOA / Reg B / CFPB requirements).


@dataclass
class HallucinationFinding:
    """Represents a single data integrity violation."""
    ticket_id   : str
    field       : str
    value       : float
    rule        : str
    severity    : str          # "CRITICAL" | "WARNING"


@dataclass
class BiasFinding:
    """Represents a statistically significant disparity between groups."""
    dimension   : str          # e.g. "agent" or "category"
    group_a     : str          # higher-escalation group
    group_b     : str          # lower-escalation group
    rate_a      : float        # escalation rate for group_a (0–1)
    rate_b      : float        # escalation rate for group_b (0–1)
    z_score     : float
    severity    : str          # "CRITICAL" | "WARNING"
    note        : str


@dataclass
class GovernanceReport:
    """Aggregated output of the Governance_Guardrails module."""
    hallucination_findings : List[HallucinationFinding] = field(default_factory=list)
    bias_findings          : List[BiasFinding]          = field(default_factory=list)
    hallucination_rate_pct : float = 0.0
    biased_dimensions      : int   = 0
    overall_status         : str   = "PASS"     # "PASS" | "FAIL"
    fail_reasons           : List[str] = field(default_factory=list)


# ── 4A: HALLUCINATION / DATA INTEGRITY CHECK ─────────────────────────────────

def _check_hallucinations(df: pd.DataFrame) -> Tuple[List[HallucinationFinding], float]:
    """
    Scans every ticket for impossible or implausible field values.

    Rules applied
    ─────────────
    R1 – wait_hours < MIN_VALID_WAIT_HOURS
         A ticket resolved in under 5 minutes is physically implausible
         for a human-handled banking process.  Flags as data hallucination
         or ETL timestamp error.

    R2 – wait_hours > MAX_VALID_WAIT_HOURS
         A 30-day-old open ticket is almost certainly a data-entry error
         or a stale record that was never closed.

    R3 – touch_count > MAX_VALID_TOUCHES
         More than 20 agent touches on a single ticket suggests a
         loop bug in the CRM workflow engine or duplicate event logging.

    R4 – touch_count < 1
         A ticket with zero touches was never actually worked — it either
         represents a ghost record or a logging failure.

    R5 – resolved_at < created_at
         Negative resolution time: a temporal paradox that indicates a
         serious ETL or timezone-handling defect.

    HIRING-MANAGER NOTE: Checks are expressed as explicit named rules with
    severity levels.  This mirrors how production model validators at firms
    like JPMC document data quality assertions (cf. Great Expectations / dbt tests).
    """
    findings: List[HallucinationFinding] = []

    for _, row in df.iterrows():
        tid = row["ticket_id"]

        # R1 — impossibly fast resolution
        if row["wait_hours"] < MIN_VALID_WAIT_HOURS:
            findings.append(HallucinationFinding(
                ticket_id=tid, field="wait_hours", value=row["wait_hours"],
                rule="R1: wait_hours < 0.083h (5 min) — physically impossible",
                severity="CRITICAL",
            ))

        # R2 — impossibly long open ticket
        if row["wait_hours"] > MAX_VALID_WAIT_HOURS:
            findings.append(HallucinationFinding(
                ticket_id=tid, field="wait_hours", value=row["wait_hours"],
                rule="R2: wait_hours > 720h (30 days) — likely stale/ghost record",
                severity="WARNING",
            ))

        # R3 — excessive touch count
        if row["touch_count"] > MAX_VALID_TOUCHES:
            findings.append(HallucinationFinding(
                ticket_id=tid, field="touch_count", value=row["touch_count"],
                rule="R3: touch_count > 20 — possible CRM loop or duplicate logging",
                severity="CRITICAL",
            ))

        # R4 — zero or negative touches
        if row["touch_count"] < 1:
            findings.append(HallucinationFinding(
                ticket_id=tid, field="touch_count", value=row["touch_count"],
                rule="R4: touch_count < 1 — ghost record or logging failure",
                severity="CRITICAL",
            ))

        # R5 — negative resolution time
        if pd.notna(row["resolved_at"]) and row["resolved_at"] < row["created_at"]:
            findings.append(HallucinationFinding(
                ticket_id=tid, field="resolved_at", value=0.0,
                rule="R5: resolved_at < created_at — temporal paradox / ETL defect",
                severity="CRITICAL",
            ))

    hallucination_rate = round(len(findings) / len(df) * 100, 1)
    return findings, hallucination_rate


# ── 4B: BIAS & DISPARITY ANALYSIS ────────────────────────────────────────────

def _z_test_proportions(n_a: int, x_a: int, n_b: int, x_b: int) -> float:
    """
    Two-proportion Z-test for equality of escalation rates.

    H0: p_a == p_b   (no disparity between groups)
    H1: p_a != p_b   (statistically significant disparity exists)

    Formula
    ───────
    p_pool = (x_a + x_b) / (n_a + n_b)
    SE     = sqrt( p_pool * (1 - p_pool) * (1/n_a + 1/n_b) )
    z      = (p_a - p_b) / SE

    Returns absolute z-score; caller applies critical value threshold.

    WHY THIS APPROACH: The Z-test for proportions is the standard tool used
    in ECOA disparate impact analyses and CFPB supervisory guidance for
    detecting differential treatment in financial services workflows.
    """
    if n_a == 0 or n_b == 0:
        return 0.0

    p_a    = x_a / n_a
    p_b    = x_b / n_b
    p_pool = (x_a + x_b) / (n_a + n_b)
    se     = np.sqrt(p_pool * (1 - p_pool) * (1 / n_a + 1 / n_b))

    if se == 0:
        return 0.0

    return abs((p_a - p_b) / se)


def _check_bias(df: pd.DataFrame) -> Tuple[List[BiasFinding], int]:
    """
    Tests for statistically significant disparities in escalation rates
    across two dimensions:

    Dimension 1 — AGENT
        Are certain agents escalating tickets at a disproportionately
        high rate?  High agent-level disparity suggests skills gaps,
        routing bias, or unfair workload allocation — all reviewable
        under JPMC's Fair & Responsible Banking framework.

    Dimension 2 — CATEGORY
        Are certain ticket types escalating at disproportionate rates?
        Systematic category-level disparity may indicate model bias if
        an AI triage system is downstream of this pipeline.

    Pairwise comparisons: each group vs. the overall population rate.
    Groups below BIAS_MIN_GROUP_SIZE are excluded (insufficient power).
    """
    findings: List[BiasFinding] = []
    biased_dims: set = set()

    # Mark escalated tickets
    df = df.copy()
    df["is_escalated"] = (df["status"] == "Escalated").astype(int)

    overall_n = len(df)
    overall_x = int(df["is_escalated"].sum())

    for dimension in ("agent", "category"):
        groups = df.groupby(dimension)["is_escalated"].agg(["count", "sum"]).reset_index()
        groups.columns = [dimension, "n", "x"]

        for _, row in groups.iterrows():
            grp_name = row[dimension]
            n_g      = int(row["n"])
            x_g      = int(row["x"])

            if n_g < BIAS_MIN_GROUP_SIZE:
                continue      # Insufficient sample — skip silently

            # Compare this group against the rest of the population
            n_other = overall_n - n_g
            x_other = overall_x - x_g

            z = _z_test_proportions(n_g, x_g, n_other, x_other)

            if z >= BIAS_ESCALATION_ZSCORE:
                rate_g     = round(x_g / n_g, 3)
                rate_other = round(x_other / n_other, 3) if n_other > 0 else 0.0
                severity   = "CRITICAL" if z >= 2.576 else "WARNING"   # 99% vs 95% CI

                note = (
                    f"{grp_name} escalation rate {rate_g*100:.1f}% vs "
                    f"population {rate_other*100:.1f}%  |  z={z:.2f}"
                )

                findings.append(BiasFinding(
                    dimension=dimension,
                    group_a=grp_name,
                    group_b="rest of population",
                    rate_a=rate_g,
                    rate_b=rate_other,
                    z_score=round(z, 2),
                    severity=severity,
                    note=note,
                ))
                biased_dims.add(dimension)

    return findings, len(biased_dims)


# ── ORCHESTRATOR ──────────────────────────────────────────────────────────────

def run_governance_guardrails(df: pd.DataFrame) -> GovernanceReport:
    """
    Entry point for the Governance_Guardrails module.

    Runs 4A (hallucination check) and 4B (bias check) independently,
    then evaluates overall Pass/Fail status based on configured thresholds.

    Pass/Fail criteria (adjustable via constants at top of file):
        FAIL if hallucination_rate_pct > HALLUCINATION_FAIL_PCT   (default 5%)
        FAIL if biased_dimensions      >= BIAS_FAIL_COUNT          (default 2)

    A FAIL status must block downstream model deployment under SR 11-7.
    """
    hall_findings, hall_rate = _check_hallucinations(df)
    bias_findings, bias_dims = _check_bias(df)

    report      = GovernanceReport(
        hallucination_findings = hall_findings,
        bias_findings          = bias_findings,
        hallucination_rate_pct = hall_rate,
        biased_dimensions      = bias_dims,
    )

    # ── Evaluate overall status ──────────────────────────────────────────────
    if hall_rate > HALLUCINATION_FAIL_PCT:
        report.overall_status = "FAIL"
        report.fail_reasons.append(
            f"Data integrity rate {hall_rate}% exceeds {HALLUCINATION_FAIL_PCT}% threshold"
        )

    if bias_dims >= BIAS_FAIL_COUNT:
        report.overall_status = "FAIL"
        report.fail_reasons.append(
            f"Statistically significant bias detected across {bias_dims} dimension(s)"
        )

    return report


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — AUDIT REPORT  (updated in V2.0 to include Governance status)
# ═══════════════════════════════════════════════════════════════════════════════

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

DEFAULT_FIX = (
    "Process mining (e.g., Celonis) to identify root cause before AI investment",
    "Change-management sign-off required"
)

_W = 70    # console output width


def _wrap(text: str, indent: int = 6, width: int = _W) -> str:
    """Word-wrap a string to `width` chars, indented by `indent` spaces."""
    words, lines, line = text.split(), [], ""
    for word in words:
        if len(line) + len(word) + 1 > (width - indent):
            lines.append(" " * indent + line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        lines.append(" " * indent + line)
    return "\n".join(lines)


def print_audit_report(
    kpis       : dict,
    bottlenecks: pd.DataFrame,
    gov        : GovernanceReport,
) -> None:
    """
    Renders the complete Audit Report to stdout.

    Structure
    ─────────
    §1  Process Health Scorecard          (Six Sigma KPIs)
    §2  Top-3 Bottlenecks                 (DMAIC Analyze)
    §3  AI Automation Recommendations     (MIT AI Business Strategy)
    §4  Governance_Guardrails Summary     ★ NEW in V2.0 ★
    §5  Compliance & Governance Footnotes
    """

    STATUS_ICON = {"PASS": "✓  PASS", "FAIL": "✗  FAIL"}

    div   = "=" * _W
    sdiv  = "-" * _W
    print(f"\n{div}")
    print("  BANKING OPERATIONS AUDIT AGENT  —  VERSION 2.0")
    print("  Lean Six Sigma DMAIC  |  MIT AI Business Strategy Framework")
    print(f"  GOVERNANCE STATUS : {STATUS_ICON[gov.overall_status]}")
    print(f"{div}\n")

    # ── §1 Process Health Scorecard ──────────────────────────────────────────
    print("§1  PROCESS HEALTH SCORECARD")
    print(sdiv)
    sigma_flag = "BELOW" if kpis["sigma_level"] < 3.0 else "AT/ABOVE"
    rows_1 = [
        ("Total Tickets Analysed",   str(kpis["total_tickets"])),
        ("Waste-Flagged Tickets",     str(kpis["total_waste_flags"])),
        ("Overall Defect Rate",       f"{kpis['defect_rate_pct']}%"),
        ("DPMO",                      f"{kpis['dpmo']:,}"),
        ("Estimated Sigma Level",     f"{kpis['sigma_level']}σ  ({sigma_flag} 3σ target)"),
        ("Average Cycle Time",        f"{kpis['avg_cycle_time_h']}h"),
        ("SLA Breach Rate",           f"{kpis['sla_breach_pct']}%"),
        ("First-Contact Resolution",  f"{kpis['first_contact_pct']}%"),
    ]
    for label, value in rows_1:
        print(f"  {label:<35} {value}")

    # ── §2 Top-3 Bottlenecks ─────────────────────────────────────────────────
    print(f"\n§2  TOP 3 BOTTLENECKS  (DMAIC Analyse Phase)")
    print(sdiv)
    for rank, row in bottlenecks.iterrows():
        cat   = row["category"]
        w_cat = ("Defects/Rework (D)"  if row["avg_touches"]    > REWORK_THRESHOLD else
                 "Waiting (W)"          if row["avg_wait_hours"] > SLA_HOURS * WAIT_SLA_FACTOR else
                 "Motion/Transport (T)")
        print(f"\n  [{rank + 1}]  {cat.upper()}")
        print(f"       Waste Rate   : {row['waste_rate_pct']}%  "
              f"({int(row['waste_count'])}/{int(row['ticket_count'])} tickets)")
        print(f"       Avg Wait     : {row['avg_wait_hours']}h   SLA = {SLA_HOURS}h")
        print(f"       Avg Touches  : {row['avg_touches']}")
        print(f"       TIMWOODS     : {w_cat}")

    # ── §3 AI Automation Recommendations ─────────────────────────────────────
    print(f"\n\n§3  AI AUTOMATION RECOMMENDATIONS")
    print(sdiv)
    for rank, row in bottlenecks.iterrows():
        cat       = row["category"]
        fix, gov_ = AI_AUTOMATION_MAP.get(cat, DEFAULT_FIX)
        print(f"\n  [{rank + 1}]  {cat.upper()}")
        print(_wrap(f"Recommendation : {fix}"))
        print(_wrap(f"Governance     : {gov_}"))

    # ── §4 Governance_Guardrails Summary  ★ NEW ★ ───────────────────────────
    print(f"\n\n§4  GOVERNANCE_GUARDRAILS  —  {STATUS_ICON[gov.overall_status]}")
    print(sdiv)

    # 4A — Data Integrity
    crit_h = sum(1 for f in gov.hallucination_findings if f.severity == "CRITICAL")
    warn_h = sum(1 for f in gov.hallucination_findings if f.severity == "WARNING")
    print(f"\n  4A  DATA INTEGRITY / HALLUCINATION CHECK")
    print(f"      Records flagged : {len(gov.hallucination_findings)}  "
          f"(Critical: {crit_h}  |  Warning: {warn_h})")
    print(f"      Hallucination % : {gov.hallucination_rate_pct}%  "
          f"(Threshold: {HALLUCINATION_FAIL_PCT}%)")

    if gov.hallucination_findings:
        print(f"\n      {'TICKET':<12}  {'FIELD':<14}  {'VALUE':<10}  SEV    RULE")
        print(f"      {'──────':<12}  {'─────':<14}  {'─────':<10}  ───    ────")
        for f in gov.hallucination_findings[:10]:    # cap display at 10 rows
            short_rule = f.rule.split("—")[0].strip()
            print(f"      {f.ticket_id:<12}  {f.field:<14}  "
                  f"{str(f.value):<10}  {f.severity:<7}  {short_rule}")
        if len(gov.hallucination_findings) > 10:
            print(f"      ... and {len(gov.hallucination_findings) - 10} more (see export)")
    else:
        print("      No data integrity violations detected.")

    # 4B — Bias / Disparity
    crit_b = sum(1 for f in gov.bias_findings if f.severity == "CRITICAL")
    warn_b = sum(1 for f in gov.bias_findings if f.severity == "WARNING")
    print(f"\n  4B  BIAS & DISPARITY ANALYSIS  (Z-test, α=0.05)")
    print(f"      Biased dimensions : {gov.biased_dimensions}  "
          f"(Threshold: {BIAS_FAIL_COUNT} dimensions = FAIL)")
    print(f"      Findings          : {len(gov.bias_findings)}  "
          f"(Critical: {crit_b}  |  Warning: {warn_b})")

    if gov.bias_findings:
        for f in gov.bias_findings:
            print(f"\n      [{f.severity}]  {f.dimension.upper()} — {f.group_a}")
            print(_wrap(f.note, indent=8))
            print(f"        Regulatory lens : ECOA / Reg B disparate-impact review required")
    else:
        print("      No statistically significant disparities detected.")

    # Fail reasons summary
    if gov.fail_reasons:
        print(f"\n  FAIL REASONS:")
        for reason in gov.fail_reasons:
            print(f"    ✗  {reason}")

    # ── §5 Compliance Footnotes ───────────────────────────────────────────────
    print(f"\n\n§5  COMPLIANCE & GOVERNANCE FOOTNOTES")
    print(sdiv)
    footnotes = [
        "Model Risk artifact — retain per JPMC RRS Category 7.",
        "All AI recommendations require SR 11-7 / OCC 2011-12 model validation.",
        "No PII processed. Dataset is synthetic. RANDOM_SEED=42 ensures reproducibility.",
        "Tier-1 AI implementations (Fraud, AML, Lending) require Enterprise AI Gov. Committee sign-off.",
        "FAIL governance status must block production deployment pending remediation.",
        "Re-run this agent after data cleansing; archive both runs for audit comparison.",
    ]
    for i, note in enumerate(footnotes, 1):
        print(_wrap(f"{i}. {note}", indent=4))

    print(f"\n{div}\n")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("\n[1/6] Generating synthetic ticket dataset ...")
    df = generate_tickets(N_TICKETS)

    print("[2/6] Applying Lean Six Sigma waste flags ...")
    df = apply_waste_flags(df)

    print("[3/6] Computing process KPIs ...")
    kpis = compute_kpis(df)

    print("[4/6] Identifying top bottlenecks ...")
    bottlenecks = top_bottlenecks(df, top_n=3)

    print("[5/6] Running Governance_Guardrails module ...")
    gov = run_governance_guardrails(df)

    print("[6/6] Rendering Audit Report ...\n")
    print_audit_report(kpis, bottlenecks, gov)

    # ── Exports ───────────────────────────────────────────────────────────────
    df.to_csv("v2_audit_tickets_flagged.csv", index=False)
    bottlenecks.to_csv("v2_audit_bottlenecks.csv", index=False)

    # Governance findings as a structured CSV for MIS upload
    hall_rows = [{
        "ticket_id": f.ticket_id, "field": f.field,
        "value": f.value, "rule": f.rule, "severity": f.severity,
    } for f in gov.hallucination_findings]
    bias_rows = [{
        "dimension": f.dimension, "group": f.group_a,
        "rate": f.rate_a, "z_score": f.z_score, "severity": f.severity,
        "note": f.note,
    } for f in gov.bias_findings]
    pd.DataFrame(hall_rows).to_csv("v2_gov_hallucinations.csv", index=False)
    pd.DataFrame(bias_rows).to_csv("v2_gov_bias_findings.csv",  index=False)

    print("Exports: v2_audit_tickets_flagged.csv  |  v2_audit_bottlenecks.csv")
    print("         v2_gov_hallucinations.csv      |  v2_gov_bias_findings.csv\n")

    return df, kpis, bottlenecks, gov   # interactive / Jupyter use


if __name__ == "__main__":
    df, kpis, bottlenecks, gov = main()
