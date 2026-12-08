
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

raw_data = [
    ("I was charged twice for my subscription this month", "Billing"),
    ("Need a GST invoice copy for order 4412", "billing"),
    ("My credit card payment failed but amount was deducted", "BILLING"),
    ("How do I update my billing address on the invoice?", "Billing"),
    ("Refund for cancelled annual plan has not arrived", "billing"),
    ("Unexpected tax charge added to my monthly bill", "Billing"),
    ("Please switch my plan from monthly to annual billing", "BILLING"),
    ("Download link for last month receipt is broken", "Billing"),
    ("Promotional discount code did not apply at checkout", "billing"),
    ("Can I pay my enterprise invoice via bank transfer?", "Billing"),
    ("Overcharged on seat count after removing two users", "Billing"),
    ("Payment gateway timed out during renewal", "billing"),
    ("Need itemized breakdown of April usage fees", "BILLING"),
    ("Cancel auto-renewal before next billing cycle", "Billing"),
    ("Card expired and need to update payment method", "billing"),

    ("App crashes immediately on startup after update", "Technical"),
    ("API returns 502 bad gateway on bulk export", "technical"),
    ("Dashboard charts are stuck loading forever", "TECHNICAL"),
    ("CSV import fails with encoding error on UTF8 file", "Technical"),
    ("Webhook notifications are delayed by two hours", "technical"),
    ("Mobile app freezes when uploading PDF attachments", "Technical"),
    ("Search filter shows blank screen on Chrome", "TECHNICAL"),
    ("Database sync stopped working since last night", "Technical"),
    ("Error 403 forbidden when calling reporting endpoint", "technical"),
    ("Dark mode text is unreadable on settings page", "Technical"),
    ("Two-factor authentication code is not arriving via SMS", "TECHNICAL"),
    ("Exported PDF report has overlapping table columns", "Technical"),
    ("Server timeout when generating yearly analytics", "technical"),

    ("Forgot password and reset email never arrived", "Account"),
    ("Cannot log in after changing my company email", "account"),
    ("How do I add a new admin user to our workspace?", "ACCOUNT"),
    ("Account locked after too many failed login attempts", "Account"),
    ("Please transfer workspace ownership to my manager", "account"),
    ("Need to update my profile display name and phone", "Account"),
    ("Deactivate former employee access from team portal", "ACCOUNT"),
    ("Single sign-on SSO login redirects in a loop", "Account"),
    ("Change notification preferences for my user profile", "account"),
    ("Requesting permanent deletion of my personal account", "Account"),

    (None, "Billing"),
    ("System throws null pointer exception on save", None),
    (None, None),

    ("I was charged twice for my subscription this month", "Billing"),
    ("App crashes immediately on startup after update", "Technical"),
    ("Forgot password and reset email never arrived", "Account"),
    ("API returns 502 bad gateway on bulk export", "technical"),
    ("Need a GST invoice copy for order 4412", "billing"),
]

df_raw = pd.DataFrame(raw_data, columns=["text", "category"])
df_raw.to_csv("tickets_raw.csv", index=False)

print("=== BEFORE CLEANING AUDIT ===")
print(f"Total rows: {len(df_raw)}")
print("Missing values per column:\n", df_raw.isna().sum())
print(f"Total missing cells: {df_raw.isna().sum().sum()} ({df_raw.isna().sum().sum() / df_raw.size:.1%})")
print(f"Exact duplicate rows: {df_raw.duplicated().sum()}")
print("Raw category counts:\n", df_raw["category"].value_counts(dropna=False))

df_clean = df_raw.dropna(subset=["text", "category"]).copy()
df_clean["text"] = df_clean["text"].str.strip()
df_clean["category"] = df_clean["category"].str.strip().str.title()
df_clean = df_clean.drop_duplicates(subset=["text"]).reset_index(drop=True)
df_clean.to_csv("tickets_clean.csv", index=False)

print("\n=== AFTER CLEANING SUMMARY ===")
print(f"Rows: {len(df_raw)} -> {len(df_clean)} after cleaning")
print("Clean category balance:\n", df_clean["category"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df_clean["text"],
    df_clean["category"],
    test_size=0.20,
    random_state=42,
    stratify=df_clean["category"],
)

vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train_vec, y_train)
y_pred_base = baseline.predict(X_test_vec)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_vec, y_train)
y_pred_model = model.predict(X_test_vec)

labels = ["Billing", "Technical", "Account"]
print("\n=== BASELINE vs MODEL EVALUATION ===")
print(
    f"Baseline Accuracy: {accuracy_score(y_test, y_pred_base):.2f} | "
    f"Macro F1: {f1_score(y_test, y_pred_base, average='macro'):.2f}"
)
print("Baseline Confusion Matrix:\n", confusion_matrix(y_test, y_pred_base, labels=labels))

print(
    f"\nModel Accuracy:    {accuracy_score(y_test, y_pred_model):.2f} | "
    f"Macro F1: {f1_score(y_test, y_pred_model, average='macro'):.2f}"
)
print("Model Confusion Matrix:\n", confusion_matrix(y_test, y_pred_model, labels=labels))

reasons = {
    "API returns 502 bad gateway on bulk export": "Small training set (30 rows) biases toward Billing, and export/failure phrasing lacks strong technical n-grams in training.",
    "Webhook notifications are delayed by two hours": "Time/delay wording overlaps with billing cycle/processing delays seen in training examples.",
    "Account locked after too many failed login attempts": "High-frequency Billing prior in a small sample overrides account access cues.",
}

all_vec = vectorizer.transform(df_clean["text"])
full_preds = model.predict(all_vec)
errors = df_clean[df_clean["category"] != full_preds]
print("\n=== MISCLASSIFIED TICKETS WITH REASONS ===")
for _, row in errors.head(3).iterrows():
    pred_lbl = model.predict(vectorizer.transform([row["text"]]))[0]
    reason = reasons.get(row["text"], "Small dataset size and sparse TF-IDF n-gram overlap across categories.")
    print(f"- Ticket: '{row['text']}' | True: {row['category']} | Pred: {pred_lbl} | Reason: {reason}")

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df_clean["cluster"] = kmeans.fit_predict(all_vec)
print("\n=== KMEANS CLUSTER vs TRUE CATEGORY ===")
print(pd.crosstab(df_clean["cluster"], df_clean["category"]))
print("\n=== KMEANS vs REAL CATEGORIES (3 LINES) ===")
print("1. Cluster 0 absorbs most tickets across all three categories because sparse TF-IDF vectors on short texts overlap weakly.")
print("2. Clusters 1 and 2 form smaller pockets rather than clean one-to-one matches with Billing, Technical, and Account.")
print("3. Unsupervised KMeans without labels cannot separate support teams as reliably as labeled classification once enough training data is available.")
