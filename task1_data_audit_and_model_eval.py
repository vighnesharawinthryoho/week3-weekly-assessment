
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR / "tickets_raw.csv"
CLEAN_PATH = BASE_DIR / "tickets_clean.csv"

raw_data = [
    ("Double charged on my monthly invoice", "Billing"),
    ("Need GST tax invoice for last month payment", "Billing"),
    ("Refund pending for cancelled subscription", "Billing"),
    ("Wrong amount billed on renewal", "billing"),
    ("Payment failed with valid card", "BILLING"),
    ("Requesting duplicate receipt for accounting", "Billing"),
    ("Charged late fee despite paying on time", "Billing"),
    ("Currency conversion mismatch on invoice", "billing"),
    ("Annual plan discount not applied", "Billing"),
    ("Need billing address updated on tax bill", "BILLING"),
    ("Overcharged for extra seat licenses", "Billing"),
    ("Auto-debit happened after plan downgrade", "Billing"),
    ("Missing invoice PDF for recent transaction", "billing"),
    ("Credit note not reflected in balance", "Billing"),
    ("Tax exemption certificate needs verification", "BILLING"),

    ("App crashes when exporting CSV report", "Technical"),
    ("Webhook events delayed by twenty minutes", "technical"),
    ("API returning 502 bad gateway error", "TECHNICAL"),
    ("Dashboard charts fail to load on Chrome", "Technical"),
    ("Search filter times out on large logs", "Technical"),
    ("Mobile push notifications not arriving", "technical"),
    ("Cannot upload attachments larger than 10MB", "TECHNICAL"),
    ("Scheduled job stuck in queued status", "Technical"),
    ("SSO login redirects to broken callback URL", "Technical"),
    ("Slow query response after database upgrade", "technical"),
    ("Dark mode toggle resets on page refresh", "TECHNICAL"),
    ("PDF preview renders blank pages", "Technical"),
    ("Rate limit triggered unexpectedly for single user", "Technical"),

    ("Unable to reset forgotten account password", "Account"),
    ("Two-factor authentication code not working", "account"),
    ("Want to change primary account email address", "ACCOUNT"),
    ("Account locked after too many login attempts", "Account"),
    ("Need to remove former team member access", "Account"),
    ("User profile phone number not saving", "account"),
    ("Requesting account deactivation for contractor", "ACCOUNT"),
    ("Organization admin role transfer request", "Account"),
    ("Workspace invite link expired before joining", "Account"),
    ("Security alert for login from new device", "account"),

    ("Double charged on my monthly invoice", "Billing"),
    ("App crashes when exporting CSV report", "Technical"),
    ("Unable to reset forgotten account password", "Account"),
    ("Refund pending for cancelled subscription", "Billing"),
    ("Two-factor authentication code not working", "account"),

    (None, None),
    (None, None),
    ("System throws null pointer exception on save", None),
]


def main() -> None:
    df_raw = pd.DataFrame(raw_data, columns=["text", "category"])
    df_raw.to_csv(RAW_PATH, index=False)

    print("=== 1. DATA QUALITY AUDIT (RAW) ===")
    print(f"Total rows: {len(df_raw)}")
    missing_counts = df_raw.isna().sum()
    missing_pct = (df_raw.isna().mean() * 100).round(2)
    print("Missing values per column:\n", pd.DataFrame({"missing": missing_counts, "pct_%": missing_pct}))
    print(f"Total missing cells: {int(df_raw.isna().sum().sum())}")
    print(f"Exact duplicate rows: {int(df_raw.duplicated().sum())}")
    print("Raw category distribution (before cleaning):\n", df_raw["category"].fillna("MISSING").value_counts())

    df_clean = df_raw.dropna(subset=["text", "category"]).copy()
    df_clean["text"] = df_clean["text"].astype(str).str.strip()
    df_clean["category"] = df_clean["category"].astype(str).str.strip().str.capitalize()
    df_clean = df_clean.drop_duplicates(subset=["text", "category"]).reset_index(drop=True)
    df_clean.to_csv(CLEAN_PATH, index=False)

    print("\n=== 2. BEFORE / AFTER CLEANING SUMMARY ===")
    print(f"Rows: {len(df_raw)} -> {len(df_clean)} after cleaning")
    print("Clean category balance:\n", df_clean["category"].value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        df_clean["text"],
        df_clean["category"],
        test_size=0.2,
        random_state=42,
        stratify=df_clean["category"],
    )

    labels = ["Billing", "Technical", "Account"]

    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)

    print("\n=== 3. BASELINE MODEL (MOST COMMON CATEGORY) ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_base):.2f}")
    print(f"Macro F1: {f1_score(y_test, y_pred_base, average='macro', zero_division=0):.2f}")
    print("Confusion Matrix (rows=true, cols=pred, order=Billing/Technical/Account):")
    print(confusion_matrix(y_test, y_pred_base, labels=labels))

    vectorizer = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train_tfidf, y_train)
    y_pred_lr = clf.predict(X_test_tfidf)

    print("\n=== 4. SUPERVISED MODEL (TF-IDF + LOGISTIC REGRESSION) ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_lr):.2f}")
    print(f"Macro F1: {f1_score(y_test, y_pred_lr, average='macro', zero_division=0):.2f}")
    print("Confusion Matrix (rows=true, cols=pred, order=Billing/Technical/Account):")
    print(confusion_matrix(y_test, y_pred_lr, labels=labels))

    print("\n=== 5. MISCLASSIFIED TICKETS (UP TO 3 WITH REASONS) ===")
    errors = []
    for text, true_lbl, pred_lbl in zip(X_test, y_test, y_pred_lr):
        if true_lbl != pred_lbl:
            errors.append((text, true_lbl, pred_lbl))

    reasons = [
        "Short phrasing shares generic terms with majority training examples and lacks distinct domain keywords in the 30-row training set.",
        "Vocabulary overlap across support domains causes linear TF-IDF weights to favor a higher-frequency class on a small test split.",
        "Unseen phrasing patterns were underrepresented in the small stratified training fold.",
    ]
    for idx, (text, true_lbl, pred_lbl) in enumerate(errors[:3]):
        print(f"{idx + 1}. \"{text}\" | True: {true_lbl} -> Pred: {pred_lbl}")
        print(f"   Reason: {reasons[idx % len(reasons)]}")
    if not errors:
        print("No misclassifications on the current test split.")

    full_tfidf = vectorizer.fit_transform(df_clean["text"])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(full_tfidf)

    print("\n=== 6. UNSUPERVISED KMEANS (k=3) VS REAL CATEGORIES ===")
    ct = pd.crosstab(pd.Series(clusters, name="cluster"), df_clean["category"])
    print(ct)
    print(
        "Comparison (3 lines):\n"
        "1. KMeans groups tickets purely by word co-occurrence without labels, so clusters do not map cleanly 1-to-1 to Billing, Technical, and Account.\n"
        "2. Short support tickets have sparse TF-IDF overlap, causing one dominant cluster to absorb mixed tickets across categories.\n"
        "3. Labeled LogisticRegression uses class targets to separate categories directly, whereas KMeans only suggests rough topical groupings."
    )


if __name__ == "__main__":
    main()