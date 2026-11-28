# NimbusForge Robotics — Commercial Product Catalog & Technical Specifications

**Document ID:** NF-PROD-003  
**Catalog Revision:** 2026.4  
**Audience:** Solutions Engineering, Sales, and Hardware Operations

NimbusForge offers three commercial autonomous robot platforms tailored to progressively harsher industrial and cold-chain environments.

---

## 1. NF-100 Strider
* **Category:** Autonomous Mobile Cart (AMR)  
* **Commercial Launch:** 2021  
* **List Price:** $38,000 USD per unit (hardware only; fleet software subscription billed separately)  
* **Maximum Payload:** 180 kg  
* **Operating Temperature Range:** 0°C to +45°C (ambient dry warehouses and light assembly floors)  
* **Battery Architecture:** **CoreCell-48V NMC**, delivering 10.0 hours of continuous runtime with 45-minute rapid opportunity charging  
* **Firmware Stack:** **StriderOS v3.4**  
* **Key Characteristics:** NimbusForge's highest-volume entry platform. Uses dual planar 2D LiDAR sensors and wheel odometry for narrow-aisle goods-to-person transport. Not rated for freezer or blast-chiller operation.

---

## 2. NF-400 Atlas-Arm
* **Category:** Dual-Arm Mobile Pick-and-Place Manipulator  
* **Commercial Launch:** 2023  
* **List Price:** $92,000 USD per unit  
* **Maximum Payload:** 25 kg combined dual-arm lift (14 kg single-arm peak)  
* **Actuator Technology:** **Kestrel-Gen2 Harmonic Actuators**, incorporating the compliant force-control hardware originally developed by Kestrel Kinematics  
* **Operating Temperature Range:** -5°C to +40°C (chilled staging docks and high-density micro-factories)  
* **Battery Architecture:** **CoreCell-72V LFP**, delivering 8.5 hours of mixed mobility and manipulation runtime  
* **Firmware Stack:** **AtlasCore v5.1**  
* **Key Characteristics:** Engineered for piece-picking, bin sorting, and automated kitting in tight aisles where traditional caged industrial arms cannot fit. Compliant wrist torque sensing allows safe operation near human pickers without physical fencing.

---

## 3. NF-750 Cobalt
* **Category:** Sub-Zero Cold-Chain Heavy Pallet & Case Robot  
* **Commercial Launch:** 2025  
* **List Price:** $148,000 USD per unit  
* **Maximum Payload:** 750 kg  
* **Perception Technology:** **Veltrix Thermal-RGB SLAM**, running the **Helios-Nav** localization stack (currently **v4.8.3** following the March 2026 stability patch)  
* **Mechanical Drivetrain:** Heavy-duty low-temperature harmonic reducers supplied exclusively by **Takanawa Precision Gears** (Osaka, Japan), lubricated with synthetic perfluoropolyether grease that stays viscous down to -35°C  
* **Operating Temperature Range:** -30°C to +25°C (deep-freeze cold-storage hubs, ice-cream depots, and pharmaceutical blast freezers)  
* **Battery Architecture:** **SolidPack-96V LiFePO4 Self-Heating**, delivering 12.0 hours of continuous operation at -25°C through active internal resistive cell conditioning  
* **Key Characteristics:** NimbusForge's flagship high-margin platform. Sealed to IP67 against condensation cycles when transitioning between sub-zero storage vaults and humid loading bays.

---

## 4. Comparative Specification Matrix

| Metric | NF-100 Strider | NF-400 Atlas-Arm | NF-750 Cobalt |
| :--- | :---: | :---: | :---: |
| **Launch Year** | 2021 | 2023 | 2025 |
| **Payload** | 180 kg | 25 kg | 750 kg |
| **Temp Range** | 0°C to +45°C | -5°C to +40°C | -30°C to +25°C |
| **Battery** | CoreCell-48V NMC (10h) | CoreCell-72V LFP (8.5h) | SolidPack-96V LiFePO4 (12h @ -25°C) |
| **Firmware** | StriderOS v3.4 | AtlasCore v5.1 | Helios-Nav v4.8.3 |
| **List Price** | $38,000 | $92,000 | $148,000 |
