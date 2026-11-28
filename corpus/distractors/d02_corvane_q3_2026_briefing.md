# Competitive Intelligence Brief — Corvane Dynamics Q3 2026 Financials & April 2026 Outage

**Document ID:** EXT-DIST-002  
**Date:** October 2026  
**Subject:** Publicly Reported Financials & Incident Summary — Corvane Dynamics

## 1. Corvane Dynamics Q3 2026 Operational Highlights
According to trade press disclosures and investor updates, **Corvane Dynamics** reported the following metrics for **Q3 2026**:
* **Q3 2026 Revenue:** **$21.8 million** (+49% YoY).
* **Annual Recurring Revenue (ARR):** **$25.2 million**, with **112% Net Dollar Retention**.
* **Gross Margin:** **39.5%** (pressured by warranty lens replacements in sub-zero depots).
* **Q3 Unit Shipments:** **230 robots** total (140 CV-150 Runner, 58 CV-400 FlexArm, 32 CV-700 FrostRunner).
* **Regional Split:** EMEA 62%, North America 21%, APAC 17%.
* **Cash Runway:** Estimated **22 months** following its $85 million Series C led by Alpine Venture Partners in 2024.

## 2. April 2026 Firmware Outage (`CV-INC-2026-0409`)
On **April 9, 2026**, Corvane Dynamics experienced a **3.0-hour fleet outage** affecting **19 CV-700 FrostRunner** units deployed at **Baltic Freeze Corp** in Gdansk, Poland (-20°C hub).
* **Incident Lead:** **Dr. Clara Lindholm** (VP of Autonomy, Munich).
* **Root Cause:** A floating-point calibration drift bug in **CV-Nav v3.9** triggered false-positive obstacle detections whenever LiDAR mirror heaters cycled on simultaneously during loading-bay defrost windows.
* **Commercial Impact:** Corvane issued a **$35,000 USD SLA credit** to Baltic Freeze Corp and deployed emergency patch **CV-Nav v3.9.1** via its internal OTA manager (`CorvaneDeploy`).
* **Customer Reaction:** Baltic Freeze Corp delayed its planned 15-unit Q4 expansion pending a winter reliability review.
