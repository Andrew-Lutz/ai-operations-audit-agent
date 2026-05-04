# AI Operations Audit Agent

Audit-defensible analytics and governance framework for detecting operational waste, measuring performance, and enforcing model validation controls.

Built for environments where **traceability, reproducibility, and compliance** are required.

---

## Overview

This project simulates and analyzes service ticket workflows to identify inefficiencies using:

* Lean (TIMWOODS) waste classification
* Six Sigma metrics (DPMO, Sigma Level)
* SR 11-7–aligned governance validation

---

## Features

### Core Analytics (v1.0)

* Log-normal ticket generation (realistic heavy-tail behavior)
* Waste detection:

  * Defects (rework)
  * Waiting (SLA breaches)
  * Motion/Transportation (duplicate touches)
* DPMO and Sigma Level using +1.5σ shift
* Bottleneck ranking with audit-friendly aggregation

### Governance Guardrails (v2.0)

* Independent validation layer (pre-report enforcement)
* Rule-based data integrity checks (R1–R5)
* Bias detection via two-proportion Z-test
* Configurable pass/fail thresholds
* Structured outputs for audit and MIS ingestion

---

## Outputs

* `v2_audit_tickets_flagged.csv` → row-level audit evidence
* `v2_audit_bottlenecks.csv` → ranked inefficiencies
* `v2_gov_hallucinations.csv` → data integrity findings
* `v2_gov_bias_findings.csv` → bias/disparity results

All outputs maintain **consistent schemas**, even on clean runs.

---

## Architecture

* Data generation → Waste detection → Metrics → Governance validation → Report output
* Governance runs as an **independent control layer** (SR 11-7 aligned)

---

## Use Cases

* Operations audit preparation
* Process improvement (Lean / Six Sigma)
* Risk & compliance validation
* Internal analytics tooling

---

## Versioning

* v1.0 — Core analytics
* v2.0 — Governance guardrails

---

## Getting Started

```bash
pip install pandas numpy scipy
python audit_agent.py
```

---

## Notes

* Deterministic outputs via seeded logic
* All calculations are reproducible and auditable
* Designed for extension into Model Inventory Systems (MIS)

