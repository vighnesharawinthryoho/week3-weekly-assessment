
import re
import numpy as np
from sentence_transformers import SentenceTransformer

FAQS = [
    ("HR", "How do I apply for maternity or paternity parental leave?"),
    ("HR", "What is the hybrid remote work policy for working remotely?"),
    ("HR", "What is the notice period required when resigning from the company?"),
    ("HR", "How do I update my emergency contact details in the HR portal?"),
    
    ("IT", "How do I reset my forgotten SSO password or unlock my account?"),
    ("IT", "How do I connect to the corporate VPN from a home network?"),
    ("IT", "How do I request a replacement laptop or monitor?"),
    ("IT", "How do I configure multi-factor authentication on a new phone?"),

    ("Payroll", "On which date is monthly employee compensation deposited?"),
    ("Payroll", "How do I download my payslip and annual tax statement?"),
    ("Payroll", "How do I submit reimbursement claims for travel expenses?"),
    ("Payroll", "How do I update my bank account details for direct deposit?"),
]

QUERIES = [
    "I cannot log in",
    "when is salary credited",
    "work from home rules",
]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def keyword_search(query: str) -> tuple[str, str, int]:
    q_tokens = tokenize(query)
    best_idx = 0
    best_overlap = -1
    for idx, (_, question) in enumerate(FAQS):
        overlap = len(q_tokens & tokenize(question))
        if overlap > best_overlap:
            best_overlap = overlap
            best_idx = idx
    dept, question = FAQS[best_idx]
    return dept, question, best_overlap


def semantic_search(
    query: str,
    model: SentenceTransformer,
    faq_embeddings: np.ndarray,
    top_k: int = 3,
) -> list[tuple[str, str, float]]:
    q_emb = model.encode(query, normalize_embeddings=False)
    scores = [
        (dept, question, cosine_similarity(q_emb, faq_embeddings[i]))
        for i, (dept, question) in enumerate(FAQS)
    ]
    scores.sort(key=lambda item: item[2], reverse=True)
    return scores[:top_k]


def main() -> None:
    model = SentenceTransformer("all-MiniLM-L6-v2")
    faq_texts = [q for _, q in FAQS]
    faq_embeddings = model.encode(faq_texts, normalize_embeddings=False)

    print("Query | Keyword result | Semantic result")
    print("-" * 110)
    for q in QUERIES:
        k_dept, k_q, k_score = keyword_search(q)
        s_top = semantic_search(q, model, faq_embeddings, top_k=3)
        s_dept, s_q, s_sim = s_top[0]
        print(
            f"{q} | [{k_dept}] {k_q} (overlap={k_score}) | "
            f"[{s_dept}] {s_q} (sim={s_sim:.3f})"
        )

    print("\n=== TOP-3 SEMANTIC MATCHES PER QUERY ===")
    for q in QUERIES:
        print(f"\nQuery: '{q}'")
        for rank, (dept, question, sim) in enumerate(
            semantic_search(q, model, faq_embeddings, top_k=3), start=1
        ):
            print(f"  {rank}. [{dept}] {question} -> cosine_similarity={sim:.3f}")

    print("\n=== WHY SEMANTIC SEARCH WINS (2 QUERIES) ===")
    print(
        "1. 'when is salary credited': Keyword matching looks for literal shared words and fails to connect "
        "'salary' or 'credited' with 'monthly employee compensation deposited', whereas embeddings capture "
        "that salary/pay relates to monthly employee compensation in Payroll."
    )
    print(
        "2. 'I cannot log in': Keyword matching relies on exact token overlap (such as 'I'), whereas semantic "
        "search links login trouble to resetting a forgotten SSO password or unlocking an account in IT."
    )


if __name__ == "__main__":
    main()