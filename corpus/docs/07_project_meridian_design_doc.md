# Project Meridian — Technical Design Document & Phase-2 Architecture

**Document ID:** NF-ENG-007  
**Status:** Phase-1 Complete; Phase-2 Approved (October 2026)  
**Technical Lead:** Tomasz Kowalski (Staff Perception & Simulation Engineer, Zurich)  
**Executive Sponsor:** Dr. Kenji Takahashi (VP of Autonomy & Perception, Zurich)  
**Hardware Partner:** Soren Halvorsen (VP of Hardware & Mechatronics, Austin)

## 1. Motivation & Objective
While NimbusForge's **NF-750 Cobalt** handles heavy 750 kg pallet movement in deep-freeze storage and the **NF-400 Atlas-Arm** excels at ambient/chilled piece-picking, customers in cold-chain logistics still rely on manual labor for mixed-case depalletizing inside sub-zero rooms. Frost-slick cardboard, shrink-wrapped frozen seafood cartons, and icy poly-bags cause conventional suction cups and rigid parallel jaws to slip.

**Project Meridian** aims to deliver NimbusForge's next-generation **sub-zero tactile gripper and on-device 4-bit vision-language grasping stack (`Meridian-VLA`)**, designed as a modular upgrade compatible with both the **NF-750 Cobalt** and **NF-400 Atlas-Arm**.

## 2. System Architecture

### Tactile Hardware Module (Austin — Soren Halvorsen's Team)
* **Cold-Compliant Elastomer Pads:** Micro-ribbed silicone-fluoropolymer fingertips paired with embedded 12x12 Hall-effect shear-force taxel arrays that maintain elasticity down to -30°C.
* **Force-Controlled Wrist:** Adapts the Kestrel-Gen2 harmonic torque-sensing interface so the gripper detects micro-slip within 4 milliseconds and dynamically increases pinch force without crushing brittle frozen cartons.

### On-Device Perception & Control (`Meridian-VLA` — Zurich, Tomasz Kowalski's Team)
* **Edge Compute Footprint:** Runs entirely locally on a **dual Orin-NX thermal-sealed compute module** capped at a strict **35W power envelope** (preventing waste heat from melting frost onto nearby optical domes).
* **Model Compression:** A 3.2B vision-language-action policy quantized to **4-bit (INT4)** achieves 28 Hz closed-loop grasp adjustment without cloud connectivity—critical inside shielded steel cold-storage vaults where Wi-Fi drops are frequent.
* **Simulation-First Training:** Every grasping policy is trained and stress-tested inside **ForgeSim v2.9**, using synthetic frost-condensation shaders and randomized friction coefficients before touching physical test cages.

## 3. Budget, Schedule & Pilot Partner
* **Phase 1 (Q1–Q3 2026 — $1.8 million):** Completed on schedule in September 2026. Demonstrated 96.4% first-attempt grasp success on frost-coated cartons inside the Austin cold test cage.
* **Phase 2 ($4.2 million):** Formally approved at the **October 15, 2026 Board Meeting**. Covers ruggedized IP67 gripper tooling in Osaka, full ForgeSim v2.9 edge-case hardening, and field pilot manufacturing.
* **Target Pilot Quarter:** **Q2 2027**.
* **Launch Pilot Customer:** **Nordic ColdChain Logistics** has signed a letter of intent to deploy 6 Meridian-equipped units at its **Oslo-Nord** depot (-22°C) during Q2 2027.

## 4. Open Engineering Risks
* **Harmonic Reducer Lead Times:** Phase-2 wrist assembly shares precision micro-reducers with Takanawa Precision Gears; capacity expansion negotiated by Hana Watanabe in Q1 2027 is a prerequisite for pilot unit delivery.
* **Thermal-Seal Condensation:** Long-term gasket wear across 500+ freeze-thaw cycles is under joint reliability verification with **Priya Nair** prior to CanaryGate qualification.
