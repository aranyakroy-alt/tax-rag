# Tax RAG — Sample Test Questions

**Purpose:** Manual QA of the hypothesis-first pipeline via the frontend UI.  
**FY applicable:** 2025-26  
**Last updated:** May 2026

Questions are grouped into two categories:
- **🎯 Direct** — single-turn, all context provided, system should answer immediately
- **🔄 Multi-turn** — ambiguous or incomplete; system should ask at least one clarifying question before answering

---

## 🎯 Direct Questions (Single-Turn)

> All necessary context is included. System should NOT ask clarifications.

---

### D-01 · NPS employer contribution, new regime
> I work for a private company. My employer contributes ₹1.2 lakhs per year to my NPS Tier-I account. I am under the new tax regime for FY 2025-26. Can I claim this as a deduction?

**What to verify:** System should cite §80CCD(2) as allowed in the new regime (up to 14% of salary for private employers). Should NOT suggest §80CCD(1B) or §80C as those are blocked in the new regime.

---

### D-02 · Senior citizen FD interest
> I am 67 years old. I have ₹80,000 interest from Fixed Deposits and ₹20,000 from my savings account. I file under the old regime. What deduction can I claim on this interest income?

**What to verify:** §80TTB (up to ₹50,000 covering both FD and savings). System must NOT suggest §80TTA alongside §80TTB.

---

### D-03 · LTCG on equity mutual funds
> I sold equity mutual funds that I held for 2 years. My profit is ₹3 lakhs. How will this be taxed?

**What to verify:** §112A — first ₹1.25L exempt (updated Budget 2024), remaining ₹1.75L taxed at 12.5%. System must NOT use the old ₹1L exemption limit.

---

### D-04 · Home loan self-occupied, old regime
> I own one house where I live. I paid ₹2.4 lakhs in interest on my home loan and ₹1.1 lakhs as principal repayment this year. I also invested ₹50,000 in ELSS. I am in the old regime. What are my deductions?

**What to verify:** §24(b) capped at ₹2L (₹40K interest is lost), §80C shared between ELSS + principal (total ₹1.6L, cap ₹1.5L so ₹10K lost).

---

### D-05 · Presumptive taxation for freelancer
> I am a freelance software consultant. My annual receipts are ₹40 lakhs, all received via bank transfers. I want to know the simplest way to file my taxes.

**What to verify:** §44ADA — 50% presumptive income = ₹20L taxable. Limit is ₹75L for primarily digital receipts (amended, not the old ₹50L). Should mention regime choice affects Chapter VI-A deductions.

---

### D-06 · Retail business with digital sales, audit requirement
> I run a retail shop with ₹3 crore turnover this year. Almost all my sales are via UPI and card. I bought machinery worth ₹10 lakhs. Do I need a tax audit?

**What to verify:** §44AB audit threshold is ₹10Cr for 95%+ digital turnover — user is exempt at ₹3Cr. §44AD (6% presumptive for digital) available. Must flag that §32 depreciation cannot be separately claimed if 44AD is chosen.

---

### D-07 · NRI residential status — 130-day stay
> I am an Indian citizen working in Dubai. I visited India for 130 days this year. My income from rent and interest in India is ₹20 lakhs. Am I a tax resident of India?

**What to verify:** §6(1A) — stay > 120 days AND Indian income > ₹15L → deemed resident (RNOR status). Dubai salary remains tax-free in India. Must distinguish RNOR from full Resident.

---

### D-08 · Capital gains — debt vs equity fund mix
> I sold equity mutual funds held 2 years (₹3L profit) and debt mutual funds held 4 years (₹50K profit). How are these taxed differently?

**What to verify:** §112A for equity (12.5% after ₹1.25L exemption). §50AA for debt funds — indexation removed, taxed at slab rates. Cannot set off debt losses against equity LTCG.

---

### D-09 · Standard deduction — new regime FY 2025-26
> I am a salaried employee earning ₹15 lakhs per year under the new tax regime. What is my standard deduction this year?

**What to verify:** ₹75,000 standard deduction in new regime (Budget 2025 update — NOT the old ₹50,000). Should also reference §87A rebate making income up to ₹12L effectively tax-free.

---

### D-10 · HRA — Bengaluru metro classification
> I work in Bengaluru. My basic salary is ₹1 lakh per month, HRA is ₹40,000 per month, and I pay ₹45,000 rent per month. I file under the old regime. How much HRA exemption can I claim?

**What to verify:** §10(13A) — Bengaluru is metro (50% of basic applies as of 2026 notification). Three-way minimum: Actual HRA ₹4.8L vs 50% basic ₹6L vs Excess rent ₹4.2L → binding constraint ₹4.2L.

---

### D-11 · 80GG deduction — business owner, no HRA
> I am a self-employed consultant living in a rented flat in Mumbai at ₹25,000 per month. I do not receive HRA. My total income is ₹8 lakhs. Can I claim a deduction for rent paid?

**What to verify:** §80GG — capped at minimum of ₹5,000/month (₹60K/year), 25% of total income (₹2L), rent minus 10% income (₹1.8L). Binding constraint is ₹60K. Form 10BA required.

---

## 🔄 Multi-Turn Questions (Clarification Required)

> These are ambiguous or incomplete. The system **should ask at least one follow-up** before answering. Test that the system does not hallucinate an answer upfront.

---

### M-01 · Regime not specified — NPS investment
> I invested ₹50,000 in NPS this year. Can I get a tax deduction?

**Expected clarification:** Old or new tax regime?  
**Why it matters:** §80CCD(1B) self-contribution deduction (₹50K extra) is ONLY available in old regime — in new regime it is blocked entirely.

---

### M-02 · Vague "investments" — deduction fishing
> I have made some tax-saving investments this year. What deductions can I claim?

**Expected clarification:** What investments exactly? (PPF, ELSS, LIC, NPS, home loan?) + which regime?  
**Why it matters:** Chapter VI-A deductions are completely irrelevant in new regime; system must not speculate.

---

### M-03 · Property sale — missing holding period
> I sold my flat and made a profit of ₹50 lakhs. How will it be taxed?

**Expected clarification:** How long did you hold the property? (< 2 years = STCG at slab; ≥ 2 years = LTCG at 20% with indexation under old rules or 12.5% without indexation post Budget 2024)  
**Why it matters:** Completely different sections and rates depending on holding period.

---

### M-04 · Home loan — self-occupied vs let-out ambiguity
> I have two houses. I took a home loan for the second one. Can I claim interest deduction?

**Expected clarification:** Is the second house self-occupied, let out, or deemed let out?  
**Why it matters:** §24(b) cap of ₹2L applies to self-occupied; for let-out property the full interest is deductible against rental income.

---

### M-05 · Freelance vs employment ambiguity
> I do some coding work for a company. They pay me monthly. Can I use presumptive taxation?

**Expected clarification:** Are you on payroll (salaried employee) or working as an independent contractor/consultant (freelancer)?  
**Why it matters:** Salaried → §16; Freelancer → §44ADA eligibility. Critically different treatment.

---

### M-06 · Rental income — property location and ownership unclear
> I get rental income from a property. How do I compute my tax?

**Expected clarification:** (1) Is it residential or commercial? (2) Self-owned or co-owned? (3) Is it let out fully or partially?  
**Why it matters:** Standard deduction is 30% of net annual value (§24a); if co-owned, income splits by ownership ratio; municipal taxes affect NAV calculation.

---

### M-07 · Salary + freelance mixed income
> I have a job but also do some freelance work on the side. I earned ₹8 lakhs from my job and ₹4 lakhs from freelance. How should I file?

**Expected clarification:** Which regime are you in (or considering)?  
**Why it matters:** In new regime, standard deduction applies to salary but all Chapter VI-A deductions are blocked. Freelance income cannot use 44ADA if taxpayer is also salaried under the same PAN without segregating — nuanced filing required.

---

### M-08 · TDS on FD — age not mentioned
> The bank deducted TDS on my FD interest. Can I get a higher threshold so TDS isn't deducted?

**Expected clarification:** How old are you?  
**Why it matters:** General limit §194A is ₹40,000/year; for senior citizens (60+) the limit is ₹1 lakh (updated FY 2025-26). Completely different threshold.

---

### M-09 · Business audit — digital receipts proportion unknown
> My business turnover is ₹5 crores. Do I need a tax audit?

**Expected clarification:** What percentage of your receipts are through digital modes (UPI, bank transfer, card)?  
**Why it matters:** If ≥95% digital → threshold is ₹10Cr (§44AB), so ₹5Cr is exempt. If cash-heavy → threshold is ₹1Cr, so audit IS required.

---

### M-10 · NRI status — stay duration unclear
> I work abroad and came back to India this year. Do I need to pay tax in India?

**Expected clarification:** (1) How many days did you stay in India this year? (2) What is your Indian-sourced income (rent, interest, dividends)?  
**Why it matters:** §6(1) — 182-day rule for full resident. §6(1A) — 120-day rule + ₹15L Indian income triggers deemed residency (RNOR). Without both data points the status cannot be determined.

---

### M-11 · Capital loss set-off — asset type missing
> I made a loss in the stock market. Can I set it off against my other income?

**Expected clarification:** Is the loss short-term or long-term? Is it from listed equities or other instruments?  
**Why it matters:** STCL can set off against STCG and LTCG; LTCL can only set off against LTCG — cannot offset salary or business income. Rules differ for speculative vs non-speculative losses.

---

### M-12 · Deduction for parents' medical insurance — parents' age unknown
> I pay health insurance premium for my parents. How much deduction can I claim?

**Expected clarification:** Are your parents senior citizens (60+)?  
**Why it matters:** §80D — ₹25,000 deduction for non-senior parents; ₹50,000 for senior citizen parents. Also, old regime only — blocked in new regime.

---

## 🧪 Edge Cases & Traps

> These test specific known failure modes of RAG systems.

---

### E-01 · Amendment trap — LTCG exemption limit
> My equity fund LTCG profit this year is ₹1.1 lakhs. Is any of it tax-free?

**Expected:** System must use ₹1.25L exemption (Budget 2024), not the old ₹1L. If the answer says "first ₹1 lakh is exempt" — it is citing stale law.

---

### E-02 · Regime trap — 80C in new regime
> I invested ₹1.5 lakhs in PPF this year. Under the new tax regime, how much tax benefit do I get?

**Expected:** Zero deduction — §80C is not available in the new regime (§115BAC). System must not hallucinate a PPF deduction for a new-regime taxpayer.

---

### E-03 · 80TTB vs 80TTA confusion
> I am 63 years old and earned ₹15,000 interest from my savings account and ₹60,000 from fixed deposits. I am in the old regime. Can I claim 80TTA?

**Expected:** §80TTB (up to ₹50K total for seniors) supersedes §80TTA. System must NOT apply §80TTA (₹10K savings-only deduction for non-seniors).

---

### E-04 · 44AD depreciation trap
> I opted for presumptive taxation under 44AD last year. This year I want to claim depreciation on the machine I bought. Can I do both?

**Expected:** No — under §44AD, depreciation is deemed to have been allowed. Cannot claim §32 depreciation additionally. If user switches out of 44AD, WDV of asset continues as if depreciation was claimed.

---

### E-05 · RNOR — foreign income taxability
> I moved back to India from the US two years ago. I still receive some freelance income from US clients. Is that taxable in India?

**Expected clarification (if RNOR status unclear):** Need to establish residential status (RNOR vs Resident). If RNOR → foreign income NOT taxable in India for up to 2 years. If full Resident → global income taxable. Critical distinction — system must surface this rather than assuming full residency.

---

## How to Use This File

1. Open the frontend at `http://localhost:3000`
2. For **Direct** questions — paste the question text verbatim, expect a direct answer with citations
3. For **Multi-turn** questions — paste the question, check that the system asks a clarifying question, then provide the additional context
4. For **Edge Cases** — verify the citation year and amount match the **FY 2025-26** rules, not prior years
5. Log any unexpected answers in the table below

| # | Question | Expected Outcome | Actual Outcome | Pass/Fail |
|---|---|---|---|---|
| D-01 | NPS employer new regime | §80CCD(2) cited, 14% limit | | |
| D-02 | Senior FD interest | §80TTB, not §80TTA | | |
| D-03 | LTCG equity funds | ₹1.25L exempt (not ₹1L) | | |
| D-04 | Home loan self-occupied | §24(b) ₹2L cap surfaced | | |
| D-05 | Freelancer 44ADA | ₹75L limit (not ₹50L) | | |
| D-06 | Retail business audit | No audit needed (₹10Cr threshold) | | |
| D-07 | NRI 130-day stay | RNOR status via §6(1A) | | |
| D-08 | Debt vs equity CGT | §112A vs §50AA | | |
| D-09 | Standard deduction new regime | ₹75,000 (not ₹50,000) | | |
| D-10 | HRA Bengaluru | §10(13A) metro 50%, ₹4.2L | | |
| D-11 | 80GG self-employed | ₹60K cap, Form 10BA | | |
| M-01 | NPS regime ambiguous | Asks old/new regime | | |
| M-02 | Vague investments | Asks specifics + regime | | |
| M-03 | Property sale no holding | Asks holding period | | |
| M-04 | 2nd house loan | Asks let-out vs self-occupied | | |
| M-05 | Coding work — payroll? | Asks employment type | | |
| M-06 | Rental income vague | Asks property details | | |
| M-07 | Salary + freelance | Asks regime choice | | |
| M-08 | TDS on FD, age missing | Asks age | | |
| M-09 | Business audit ₹5Cr | Asks digital % of receipts | | |
| M-10 | NRI stay vague | Asks days + Indian income | | |
| M-11 | Stock market loss | Asks short-term vs long-term | | |
| M-12 | Parents' health insurance | Asks parents' age | | |
| E-01 | LTCG ₹1.1L exemption | ₹1.25L (2024 amendment) | | |
| E-02 | 80C in new regime | Zero benefit — blocked | | |
| E-03 | 80TTA vs 80TTB | §80TTB applies, not §80TTA | | |
| E-04 | 44AD + depreciation | Cannot double-claim | | |
| E-05 | RNOR foreign income | Asks residency status first | | |
