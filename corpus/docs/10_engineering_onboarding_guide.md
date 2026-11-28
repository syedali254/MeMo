# NimbusForge Robotics — Engineering Onboarding & Internal Systems Guide

**Document ID:** NF-ENG-010  
**Revision:** Fall 2026  
**Audience:** New Engineering Hires (Austin, Zurich, Osaka)

Welcome to NimbusForge Engineering! This guide introduces our core internal platforms, system owners, deployment rules, and recurring technical rituals.

## 1. Core Internal Platforms & Code Owners

### ForgeSim (Current Version: `v2.9`)
* **Code Owner:** **Tomasz Kowalski** (Staff Perception & Simulation Engineer, Zurich)
* **Purpose:** GPU-accelerated physics and **frost-condensation simulator** used to validate navigation, perception, and grasping policies before physical robot testing.
* **Key Features:** Simulates sensor lens icing, thermal-camera drift over accelerated 30-day clock-skew runs, and randomized frozen-packaging friction profiles for **Project Meridian**.
* **Weekly Architecture & Scenario Review:** Held every **Wednesday at 15:00 CET** (08:00 CST in Austin), chaired by Tomasz Kowalski.

### TelemetryBus (Current Version: `v3.1`)
* **Code Owner:** **Priya Nair** (Principal Fleet Reliability Engineer, Austin)
* **Purpose:** Low-bandwidth **gRPC/Protobuf** telemetry bus streaming real-time robot diagnostics, battery thermal states, localization confidence scores, and monotonic buffer health over congested warehouse Wi-Fi and private 5G networks.
* **Alerting Rule:** Any localization confidence drop below `0.82` or drift accumulator exceeding `70%` capacity automatically pages the active 24/7 fleet on-call engineer.

### CanaryGate (Current Version: `v2.4`)
* **Code Owner:** **Priya Nair** (Principal Fleet Reliability Engineer, Austin)
* **Purpose:** Mandatory **3-tier staged Over-The-Air (OTA) firmware rollout system** governing StriderOS, AtlasCore, and Helios-Nav releases.
* **Release Gates (Updated Post-INC-2026-0314):**
  1. *Tier 0 (Simulation Gate):* Automated 30-day accelerated clock-skew suite in **ForgeSim v2.9**.
  2. *Tier 1 (Cold-Chamber Soak):* Minimum **48-hour continuous cold-chamber soak test** on physical Austin or Osaka test hardware.
  3. *Tier 2 (Canary Fleet):* Rollout to at most 5% of customer units for 72 hours before global promotion.
* **Permission Rule:** Only engineers holding active **Class A Safety Clearance** may approve a Tier 2 production promotion in CanaryGate.

### Helios-Nav (Current Version: `v4.8.3`)
* **Code Owner:** **Maren Lindqvist** (Staff Navigation & Localization Engineer, Zurich)
* **Purpose:** Sub-zero thermal-RGB SLAM and localization software stack originally derived from Veltrix Vision Labs, powering every **NF-750 Cobalt** unit in production.

## 2. Working Across Austin, Zurich, and Osaka
* **Core Overlap Window:** Austin–Zurich engineering syncs happen between **08:00–11:00 CST (15:00–18:00 CET)** on Tuesdays and Wednesdays (the mandatory hybrid in-office collaboration days for Software & Autonomy teams).
* **Hardware Test Cage Access:** Do not enter the live NF-750 Cobalt test bay in Austin or the Osaka burn-in chamber without an active **Class A Safety Clearance** badge and a second buddy stationed at the hardware E-stop console.
* **First-Month Checklist for New Hires:**
  1. Complete safety orientation (Class B for all engineers; Class A if touching NF-750 hardware or CanaryGate OTA deploys).
  2. Run your first frost-condensation scenario in `ForgeSim v2.9` and inspect telemetry logs via `TelemetryBus v3.1`.
  3. Attend Tomasz Kowalski's Wednesday 15:00 CET ForgeSim review and Priya Nair's Thursday Fleet Reliability review.
