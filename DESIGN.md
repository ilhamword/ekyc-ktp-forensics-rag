# DESIGN.md: VerifID Indonesia (Civic Identity & FinTech Compliance Architecture)

## 1. Visual Thesis & Craft Direction
- **Identity:** VerifID Indonesia is a B2B2C e-KYC identity verification and regulatory audit platform governed by **POJK No. 8 Tahun 2023**, **UU No. 27 Tahun 2022 (UU PDP)**, and **Kemendagri Dukcapil** 16-digit NIK rules.
- **Anti-Default Commitment:** No Tailwind slate/emerald (`#0F172A` / `#059669`) SaaS kit clones, no warm-cream terracotta editorial stereotypes, no generic `Plus Jakarta Sans` / `Inter` display defaults, no ALL-CAPS eyebrow kickers above headings, no 3-figure stat strips under the hero, no fake sci-fi laser stick-figure SVGs, and no nested card-inside-card chrome (`[nested-cards] = 0`).
- **Structural Principles:**
  - *Persuade mode (`/` anonymous landing):* Editorial clarity on mineral chalk canvas paired with an authentic, interactive identity verification sheet preview and a live API payload terminal.
  - *Operate mode (`/` logged-in workspace & `/admin` console):* Predictable `1px` architectural hairlines (`divide-y`), high scannability, calm daylight neutrals, semantic state badges paired with crisp icon/label cues, and zero unnecessary container nesting.

## 2. Color Tokens (WCAG AA / AAA Verified via contrast-check.py)
- **Primary Canvas (Mineral Chalk):** `#F6F7F5`
- **Elevated Sheet Surface:** `#FFFFFF`
- **Subtle / Recessed Putty Surface:** `#ECEEE9`
- **Hairline Border / Divider:** `#E1E3DE`
- **Control Input Border:** `#D1D5CE`
- **Primary Ink:** `#111312` (`18.65:1` on `#FFFFFF`, `17.36:1` on `#F6F7F5`)
- **Secondary Ink:** `#4A4F4B` (`8.36:1` on `#FFFFFF`, `7.78:1` on `#F6F7F5`)
- **Muted Metadata Ink:** `#5F645F` (`5.62:1` on `#F6F7F5`, `5.17:1` on `#ECEEE9`)
- **Primary Brand Accent (Deep Archipelago Pine):** `#0A5C48` (`7.96:1` with `#FFFFFF`, hover `#074737` `10.68:1`)
- **Daylight Technical Surface (JSON / Log Trace / Sidebar):** `#F6F7F5` / `#ECEEE9` (`border #E1E3DE`, ink `#111312` with pine `#064234` highlights, zero dark terminal hacker blocks)
- **Deep Pine Architectural Split (`/login` left panel):** `#06372C` (`12.07:1` with `#F4F5F3`, muted `#C7DAD4`)
- **Semantic Status Surfaces:**
  - *Approved / Verified:* Background `#E6F1ED`, Border `#B7D9CF`, Text `#064234` (`9.89:1`)
  - *Manual Review:* Background `#FEF7E6`, Border `#F3D89B`, Text `#7A4B00` (`6.94:1`)
  - *Rejected / Fraud Alert:* Background `#FDF0F1`, Border `#F3C4C9`, Text `#931D2D` (`7.71:1`), Action Fill `#B91C1C` (`6.47:1` with `#FFFFFF`)

## 3. Typography (Self-Hosted WOFF2 Variable Fonts)
- **Primary Display & UI Font:** `Schibsted Grotesk` (weights `400`, `500`, `600`, `700`, `800`, self-hosted at `/static/fonts/schibsted-grotesk-*.woff2`). Tight optical tracking (`-0.025em`) on headlines (`text-wrap: balance`), clear sentence-case copy (`text-wrap: pretty` on body copy, `65-75ch` measure).
- **Technical Monospace:** `JetBrains Mono` (weights `400`, `500`, `600`, `700`, self-hosted at `/static/fonts/jetbrains-mono-*.woff2`). Strictly reserved for NIK digits, Reference IDs (`KYC-...`), timestamps, SHA-256 digests, JSON payloads, and biometric telemetry (`font-variant-numeric: tabular-nums`).

## 4. Layout & Mechanical Hygiene Rules
- **Zero Nested Cards (`[nested-cards] = 0`):** Never nest rounded bordered boxes inside another rounded bordered box. Inside a sheet or drawer, separate groups using spacing (`gap-6`, `py-4`) and `1px` bottom/vertical hairlines (`border-b border-[#E1E3DE]`, `divide-y`).
- **Zero Broken Images (`[broken-image] = 0`):** Never render empty `src` placeholder image tags in raw HTML. Inject real images only when available (`ktp_face_thumb`, upload `FileReader`, QR base64 data URI) or show clean HTML icon frames when empty.
- **Preserved Surface Contracts:** Maintain all RBAC guards, Live Kemendagri 6-digit region detection (`/api/public/nik-region`), 3-stage active liveness (`/api/liveness/probe`), Verified KYC Pass (`#kyc-pass-card`), `/verify/{ref_id}`, and Admin Console views (`#admin-sidebar`, `#detail-drawer-panel`, `#hermes-inference-badge`, `#view-analytics`, `#view-playground`, `#view-knowledge`, Copilot RAG).
