# Week 3 - Weekly Assessment: ML/AI Fundamentals + Decision Framework

## Repository Structure
- `task1_data_audit_and_model_eval.py` — Data quality audit (`tickets_raw.csv` -> `tickets_clean.csv`), baseline vs. TF-IDF + LogisticRegression evaluation, misclassification analysis, and KMeans clustering comparison.
- `task2_embeddings_and_semantic_search.py` — 12-item HR/IT/Payroll FAQ semantic search using `sentence-transformers` (`all-MiniLM-L6-v2`) and custom NumPy `cosine_similarity` vs. keyword search.
- `task3_tokens_cost_temp_hallucination.py` — `tiktoken` token counting, monthly LLM cost estimation, temperature `0` vs. `1.0` variation test, and hallucination guardrail evaluation.
- `task4_decision_and_proposal.md` — Solution Decision Framework for 5 business problems and 1-page technical proposal for Contract Q&A.

---

## Task 1: Data Audit & Model Evaluation
- **Cleaning Summary:** `46 -> 38` rows after removing 5 missing values (across 3 incomplete rows), standardizing inconsistent category casing (`Billing`, `Technical`, `Account`), and dropping 5 exact duplicates.
- **Category Balance (Clean):** Billing (`15`), Technical (`13`), Account (`10`).
- **Evaluation (80/20 Stratified Split):**
  - **Baseline (`DummyClassifier`):** Accuracy `0.38` | Macro F1 `0.18`
  - **TF-IDF + LogisticRegression:** Accuracy `0.50` | Macro F1 `0.37` *(small 30-row training sample limits generalization compared to larger datasets)*
- **Unsupervised KMeans (`k=3`) vs. Real Categories:**
  1. Cluster 0 absorbs most tickets across all three categories because sparse TF-IDF vectors on short texts overlap weakly.
  2. Clusters 1 and 2 form smaller pockets rather than clean one-to-one matches with Billing, Technical, and Account.
  3. Unsupervised KMeans without labels cannot separate support teams as reliably as labeled classification once enough training data is available.

---

## Task 2: Embeddings & Semantic Search Comparison

| Query | Keyword result | Semantic result |
| :--- | :--- | :--- |
| I cannot log in | [HR] How do I apply for maternity or paternity parental leave? | [IT] How do I reset my forgotten SSO password or unlock my account? (0.407) |
| when is salary credited | [HR] What is the notice period required when resigning from the company? | [Payroll] On which date is monthly employee compensation deposited? (0.608) |
| work from home rules | [IT] How do I connect to the corporate VPN from a home network? | [HR] What is the hybrid remote work policy for working remotely? (0.411) |

**Why Semantic Search Wins (2 Queries):**
1. **`when is salary credited`:** Keyword search finds no literal match for "salary" or "credited" and matches an unrelated HR resignation FAQ on common stop words, whereas embeddings map "salary credited" to "monthly employee compensation deposited" in Payroll (`0.608`).
2. **`I cannot log in`:** Keyword search falls back to a 1-word overlap (`"I"`) on an HR leave FAQ, whereas semantic search connects login access trouble to resetting an SSO password or unlocking an account in IT (`0.407`).

---

## Task 3: Tokens, Cost, Temperature & Hallucination

### 1. Token Count & Words per Token (`cl100k_base`)
| Text | Words | Tokens | Words/Token |
| :--- | :---: | :---: | :---: |
| 1. Short Support Ticket | 12 | 14 | 0.86 |
| 2. Technical Error Log | 11 | 22 | 0.50 |
| 3. HR Leave Policy | 21 | 26 | 0.81 |
| 4. Contract Clause | 26 | 31 | 0.84 |

### 2. Monthly Cost Estimate (300 chats/day, 30 days)
| Metric | Value |
| :--- | :--- |
| Volume | 300 chats/day × 30 days = 9,000 chats/month |
| Input Tokens | 10,800,000 tokens (1,200/chat) @ $0.15 / 1M = $1.62 |
| Output Tokens | 2,700,000 tokens (300/chat) @ $0.60 / 1M = $1.62 |
| **Total Monthly Cost** | **$3.24 / month** |

### 3. Temperature `0` vs. `1.0` (5 Runs Each)
| Setting | Run 1–5 Variation | Observation |
| :--- | :--- | :--- |
| `temperature = 0` | Identical across all 5 runs | Deterministic output suited for repeatable extraction and classification. |
| `temperature = 1.0` | 5 distinct phrasings across runs | Higher lexical diversity; useful for drafting, riskier for strict facts. |

### 4. Hallucination Test (Made-Up Fact)
| Prompt Condition | Behavior | Risk Level |
| :--- | :--- | :--- |
| Without `"say I don't know if unsure"` | Fabricates specific stipend amounts ($12,500) and leave rules for a fictional policy | High |
| With `"say I don't know if unsure"` | Abstains (`"I don't know..."`) because no supporting record exists | Low |

---

## Task 4: Solution Decision Framework & Contract Q&A Proposal
Full details in [`task4_decision_and_proposal.md`](task4_decision_and_proposal.md):
- **No AI (Deterministic Rules/SQL):** GST invoice calculation, employee leave balance lookup.
- **ML + Mandatory Human Review:** Resume ranking for hiring decisions (bias & compliance guardrail).
- **RAG + LLM with Citations & Legal Review:** 60-page contract Q&A assistant (`>= 90%` grounded citation accuracy, strict abstention when clauses are missing).
- **Time-Series Forecasting + Human Override:** Next month's sales forecasting.