
import numpy as np
from sentence_transformers import SentenceTransformer

faqs = [
    {"dept": "HR", "q": "How many annual paid leaves and sick days do employees get?", "a": "You receive 18 paid annual leaves and 10 sick days per calendar year."},
    {"dept": "HR", "q": "What is the hybrid remote work policy for working remotely?", "a": "Employees may work remotely up to 2 days per week with manager approval."},
    {"dept": "HR", "q": "How do I apply for maternity or paternity parental leave?", "a": "Submit parental leave requests in the HR portal at least 30 days in advance."},
    {"dept": "HR", "q": "What is the notice period required when resigning from the company?", "a": "Standard notice period is 60 days for confirmed full-time employees."},

    {"dept": "IT", "q": "How do I reset my forgotten SSO password or unlock my account?", "a": "Use the self-service password reset link or contact IT helpdesk to unlock access."},
    {"dept": "IT", "q": "How do I connect to the corporate VPN from a home network?", "a": "Open Cisco AnyConnect, select the India-Corp gateway, and approve the MFA prompt."},
    {"dept": "IT", "q": "Who approves software installation requests on company laptops?", "a": "Submit a ticket in the IT Service Desk; licensed tools are approved within 24 hours."},
    {"dept": "IT", "q": "What should I do if my company laptop is lost or stolen?", "a": "Report immediately to IT Security so the device can be remotely wiped."},

    {"dept": "Payroll", "q": "On which date is monthly employee compensation deposited?", "a": "Monthly pay is credited to your bank account on the last working day of each month."},
    {"dept": "Payroll", "q": "Where can I download my monthly payslip and Form 16 tax statement?", "a": "Log in to the Payroll portal under My Documents to download payslips and Form 16."},
    {"dept": "Payroll", "q": "How do I submit investment proofs for income tax declaration?", "a": "Upload Section 80C and HRA proofs in the tax portal before January 15."},
    {"dept": "Payroll", "q": "How long does travel expense reimbursement take after approval?", "a": "Approved expense claims are reimbursed within 7 working days."},
]

model = SentenceTransformer("all-MiniLM-L6-v2")
faq_texts = [item["q"] for item in faqs]
faq_embeddings = model.encode(faq_texts)


def cosine_similarity(a, b):
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot_product / (norm_a * norm_b))


def semantic_search(query, top_k=3):
    q_emb = model.encode([query])[0]
    scored = []
    for idx, emb in enumerate(faq_embeddings):
        score = cosine_similarity(q_emb, emb)
        scored.append((score, faqs[idx]["dept"], faqs[idx]["q"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def keyword_search(query):
    q_words = set(query.lower().split())
    best_match = None
    best_overlap = 0
    for item in faqs:
        faq_words = set(item["q"].lower().replace("?", "").split())
        overlap = len(q_words.intersection(faq_words))
        if overlap > best_overlap:
            best_overlap = overlap
            best_match = (overlap, item["dept"], item["q"])
    return best_match if best_match else (0, "None", "No keyword match found")


queries = ["I cannot log in", "when is salary credited", "work from home rules"]
rows = []

for q in queries:
    kw = keyword_search(q)
    sem = semantic_search(q, top_k=3)
    top1 = sem[0]
    print(f"\nQuery: '{q}'")
    print(f"  Keyword Top-1:  [{kw[1]}] {kw[2]} (overlap={kw[0]})")
    for rank, (score, dept, faq_q) in enumerate(sem, start=1):
        print(f"  Semantic Top-{rank}: [{dept}] {faq_q} (score={score:.3f})")
    rows.append((q, f"[{kw[1]}] {kw[2]}", f"[{top1[1]}] {top1[2]} ({top1[0]:.3f})"))

print("\n=== COMPARISON TABLE ===")
print("| Query | Keyword result | Semantic result |")
print("| :--- | :--- | :--- |")
for q, kw_res, sem_res in rows:
    print(f"| {q} | {kw_res} | {sem_res} |")

print("\n=== WHY SEMANTIC SEARCH WINS (2 QUERIES) ===")
print("1. 'when is salary credited': Keyword search has no 'salary' or 'credited' match and picks an HR resignation FAQ on incidental words, whereas embeddings map 'salary credited' to 'monthly employee compensation deposited' in Payroll.")
print("2. 'I cannot log in': Keyword search falls back to a 1-word overlap ('I') on an HR leave FAQ, whereas semantic search connects login/account access issues to resetting an SSO password or unlocking an account in IT.")
