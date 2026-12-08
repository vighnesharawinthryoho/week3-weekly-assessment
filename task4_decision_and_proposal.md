# Task 4: Solution Decision Framework and Contract Q&A Proposal

## 1. Solution Decision Framework Table

| Problem | Input Type | Output Type | Constraints (Latency, Cost, Explainability) | Tool Choice | Human Review & AI Guardrail |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. GST calculation on invoices** | Structured numbers (subtotal, tax slab, state code) | Exact tax amount & total | `< 10 ms` latency, near-zero cost, 100% auditable | **Deterministic code / SQL rules** | **DO NOT use AI.** Exact tax arithmetic must never be probabilistic. |
| **2. Current leave balance of an employee** | Employee ID & leave ledger table | Exact remaining days | `< 50 ms` latency, near-zero cost, exact audit trail | **Database query / HR API** | **DO NOT use AI.** Direct database lookup is faster, cheaper, and 100% accurate. |
| **3. Ranking resumes for a role** | Unstructured PDF/text resumes + job description | Ranked shortlist + skill match reasons | Batch (`< 5 sec`), low cost, high fairness & explainability | **Structured skill extraction + embeddings similarity** | **Human MUST review** shortlisted and borderline candidates to prevent hiring bias. |
| **4. Answering questions from a 60-page contract** | Long unstructured PDF (60 pages) + user question | Grounded answer with exact clause citations | `< 3 sec` latency, low per-query cost, clause-level traceability | **RAG (Chunking + Vector Search + LLM with citations)** | **Human (legal/manager) MUST review** answers before signing or making legal commitments. |
| **5. Forecasting next month's sales** | Historical time-series sales, seasonality, promo calendar | Numeric sales forecast + confidence range | Offline batch, low cost, clear driver explanation | **Classical Time-Series / Tabular ML (LightGBM / Prophet)** | **Human (finance/sales lead) MUST review** anomalies before locking inventory budgets. |

---

## 2. One-Page Technical Proposal: 60-Page Contract Q&A Assistant

**Problem**
Legal, procurement, and sales staff spend hours manually searching 60-page vendor and customer contracts to check renewal dates, liability caps, and payment terms. Manual review slows down deal approvals and increases the risk of missing buried obligations.

**Recommended approach**
We recommend a Retrieval-Augmented Generation (RAG) pipeline that splits contracts into clause-level chunks, retrieves the top matching sections using semantic embeddings, and instructs an LLM at **temperature `0`** to answer strictly from those retrieved clauses with page and section citations. Unlike pasting full contracts into a general chat window, chunked retrieval lowers token costs, stays well inside context limits, and forces the model to cite exact source text or say *"Not found in contract."*

**Data requirements**
We need clean, machine-readable PDF or DOCX contract files (with OCR applied to any scanned pages), plus a validation set of **50 real contract questions** paired with verified clause answers written by legal or operations reviewers.

**Evaluation metric**
We measure retrieval recall (whether the right contract clause is retrieved in the top 5 chunks), answer faithfulness (zero unsupported claims), and citation accuracy. Our numeric targets are **at least 0.90 retrieval recall**, **at least 0.95 faithfulness** (no hallucinated terms), and **at least 0.90 exact page/clause citation accuracy** across the 50-question test set.

**Estimated build time**
Building and validating this assistant will take **10 working days**: 2 days for PDF text extraction and clause-aware chunking, 3 days for embedding indexing and retrieval tuning, 3 days for grounded prompt design with citation display, and 2 days for accuracy testing on the 50 validation questions.

**Key trade-offs**
Strict grounding at temperature `0` prevents invented legal terms, but the assistant will decline to answer questions that require broad interpretation across many disconnected sections. Requiring human review for high-stakes legal decisions adds a verification step, yet protects the company from costly contract misinterpretation.

**Assumptions**
Contracts are primarily in English, scanned documents have legible text for OCR, and staff treat the tool as a fast clause-finding assistant rather than a replacement for formal legal sign-off.

---

## 3. 3-Minute Presentation Defense: "Why Not Just Ask ChatGPT?"

1. **Privacy & Confidentiality:** Uploading unredacted 60-page customer or vendor contracts into a public consumer chat tool risks exposing confidential pricing and legal terms, whereas a private RAG pipeline keeps data inside company-controlled infrastructure.
2. **Cost & Context Efficiency:** Sending 60 pages on every single question wastes tokens and increases latency; retrieving only the top relevant clauses cuts token usage substantially.
3. **Verifiable Citations & Guardrails:** General chat tools can blend outside legal knowledge or guess when a clause is missing, while our RAG setup locks temperature to `0`, enforces *"say I don't know if unsure"*, and displays exact page numbers so a reviewer can verify every answer quickly.
