# Task 4: Solution Decision Framework & Contract Q&A Technical Proposal

## 1. Solution Decision Framework (5 Business Problems)

| Problem | Input Type | Output Type | Constraints (Latency, Cost, Explainability) | Tool / Approach Choice | Human-in-the-Loop & "No AI" Rule |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. GST calculation on invoices** | Structured invoice line items, HSN/SAC codes, tax rates, buyer/seller state | Exact tax breakdown & total invoice amount | **Latency:** <100 ms<br>**Cost:** Near zero<br>**Explainability:** 100% deterministic audit trail | **Deterministic rules engine / SQL / accounting logic** | **No AI.** Do not use LLMs or ML models; tax math must be exact and auditable. |
| **2. Current leave balance of an employee** | Employee ID & leave ledger records in HR database | Exact remaining leave days by leave type | **Latency:** <200 ms<br>**Cost:** Near zero<br>**Explainability:** Exact ledger trace | **Direct SQL query / HRMS API** | **No AI.** Leave balances are authoritative database records, not probabilistic predictions. |
| **3. Ranking resumes for a role** | Candidate resumes, job description, role skill requirements | Ranked candidate shortlist + match rationale | **Latency:** A few seconds per batch<br>**Cost:** Low–moderate<br>**Explainability:** High (auditable criteria) | **Structured scoring rubric + ML/embeddings ranker** (no autonomous hiring/rejection) | **Mandatory Human Review.** Recruiter must review every candidate and approve shortlists to prevent bias. |
| **4. Answering questions from a 60-page contract** | Natural-language legal/commercial questions + 60-page contract corpus | Cited clause answer or explicit abstention ("not found") | **Latency:** <3–5 s<br>**Cost:** Low–moderate per query<br>**Explainability:** High (source clause & page citations) | **RAG (chunking + embeddings + vector search) + constrained LLM** | **Human-in-the-Loop for Legal/Sign-off.** Legal counsel reviews high-stakes or ambiguous clauses; AI abstains if unsupported. |
| **5. Forecasting next month's sales** | Historical monthly/weekly sales, seasonality, promotions, pricing | Next-month point forecast + confidence interval | **Latency:** Batch / <2 s<br>**Cost:** Low<br>**Explainability:** Moderate (trend & seasonality drivers) | **Statistical / ML time-series forecasting** (e.g., ARIMA / Prophet / gradient boosting) | **Human Review / Override.** Sales & finance leads review assumptions before setting targets or budgets. |

---

## 2. One-Page Technical Proposal: 60-Page Contract Q&A Assistant

### Problem & Objective
Teams reviewing vendor, client, or partner agreements need fast answers from 60-page contracts without manually scanning every section. The assistant will answer questions strictly grounded in the contract text, cite the exact clause/section, and abstain when a clause is absent or ambiguous.

### Recommended Approach
* **Document Ingestion & Clause-Aware Chunking:** Parse PDFs/DOCX files while preserving headings, section numbers, and page metadata. Split into ~400–600 token chunks with ~10–15% overlap so clauses stay intact.
* **Hybrid / Semantic Retrieval:** Embed chunks into a vector index and retrieve top-k (`k=4–6`) relevant passages per query, paired with metadata filtering by contract/document ID.
* **Grounded Generation & Guardrails:** Pass only retrieved chunks to the LLM with a strict system instruction: answer only from provided context, include `[Section / Page]` citations for every claim, and respond *"I cannot find this in the provided contract"* when evidence is missing.

### Data Requirements
* **Source Documents:** Executed and draft contracts (PDF/DOCX), clause taxonomy/glossary, and sample Q&A pairs written by legal/operations reviewers.
* **Data Hygiene & Access Control:** Clean OCR/text-extraction errors, tag confidentiality/access permissions per contract, and never train public foundation models on confidential client agreements.

### Evaluation Metric & Target
* **Primary Metric:** **Grounded Citation Accuracy** (percentage of answers where every factual claim is directly supported by the cited contract passage, with zero fabricated clauses).
* **Target:** **>= 90%** grounded citation accuracy and **>= 95%** appropriate abstention rate on unanswerable/missing-clause test questions before production rollout.
* **Secondary Checks:** P95 response latency `< 5 seconds` and cost per query tracked in logs.

### Estimated Build Time
* **Total Estimate:** **~2–3 weeks** (10–15 working days) for an MVP:
  * *Days 1–3:* Document parsing, clause-aware chunking, and permission tagging.
  * *Days 4–7:* Embedding pipeline, vector retrieval, citation prompt, and abstention guardrails.
  * *Days 8–12:* Evaluation set creation, accuracy/abstention testing, and prompt/retrieval tuning.
  * *Days 13–15:* Reviewer UI/workflow integration, logging, and legal sign-off.

### Key Trade-Offs
* **Chunk Size vs. Context Precision:** Small chunks improve retrieval precision on specific clauses but can split multi-paragraph conditions; larger chunks keep context but add noise and higher token cost.
* **Strict Abstention vs. Helpful Coverage:** Requiring exact textual support reduces hallucinations sharply but may refuse loosely worded questions unless query/retrieval recall is tuned.
* **Latency & Cost vs. Model Strength:** Using a fast, cost-effective model with strong retrieval keeps latency and unit cost low, reserving heavier reasoning models for complex multi-clause comparisons.

---

## 3. 3-Minute Presentation & "Why Not Just Ask ChatGPT?"

### 3-Minute Spoken Walk-Through (~420 words)
> "Across the five business problems, our main takeaway is matching the tool to the risk and determinism of the task. For GST invoice calculations and employee leave balances, we should **not** use AI—exact rules and database queries give instant, auditable answers with zero hallucination risk. For ranking resumes, a lightweight ranking aid can help sort criteria, but **human review is mandatory** to prevent hiring bias. For next month's sales forecast, time-series forecasting is the right fit, with finance and sales reviewing assumptions.
>
> For the **60-page contract Q&A assistant**, our recommended architecture is **Retrieval-Augmented Generation (RAG)** with clause and page citations plus a strict abstention rule when a clause isn't in the document. To build this well, we need clean contract files, section/page metadata, access permissions, and a legal-reviewed evaluation set. Our target is **at least 90% grounded citation accuracy** and **95%+ abstention** on missing clauses, keeping responses under five seconds. We estimate **2 to 3 weeks** to build an MVP, trading off chunk size, abstention strictness, and token cost.
>
> Now, **why not just ask ChatGPT** directly in a standard chat window? First, **privacy and governance**: pasting confidential contracts into a general chat interface risks exposing sensitive terms or violating client confidentiality rules if not governed properly. Second, **context and recall limits**: dumping a 60-page contract into a raw prompt without structured retrieval and metadata makes it easier to miss buried clauses or lose track of exact section numbers. Third, **no enforced abstention or workflow control**: a general chat assistant is trained to be helpful and may infer or guess when a contract is silent, whereas a RAG workflow enforces citations, logs queries, routes edge cases to legal counsel, and keeps behavior consistent across the team."