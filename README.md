# Week 3 – Weekly Assessment

## Folder Contents
- `task1_data_audit_ml.py`: Generates `tickets_raw.csv` (46 rows) and `tickets_clean.csv` (38 rows), compares a majority baseline (`0.38` accuracy) against TF-IDF + LogisticRegression, and runs KMeans (`k=3`) clustering.
- `task2_semantic_search.py`: Embeds 12 HR, IT, and Payroll FAQs using `sentence-transformers` (`all-MiniLM-L6-v2`), implements `cosine_similarity(a, b)` with `numpy`, and compares keyword vs. semantic search on test queries.
- `task3_llm_economics.py`: Counts tokens and words-per-token using `tiktoken` (`cl100k_base`) across 4 texts and estimates monthly LLM API cost for 300 chats/day (`$3.24/month` at `$0.15/1M` input and `$0.60/1M` output).
- `task4_decision_and_proposal.md`: Contains the Solution Decision Framework table for 5 business problems, human-review / no-AI guardrails, and the 1-page proposal for a 60-page Contract Q&A assistant.

## Key Decisions
- Kept all assessment scripts and generated CSVs in an isolated directory (`Week 3-Assessment`) with `.env`, `.venv/`, and `__pycache__/` excluded via `.gitignore`.
- Used deterministic rules/database queries where exact arithmetic or account state is required, classical ML where small structured/text datasets suffice, and grounded RAG with human review for contract Q&A.
