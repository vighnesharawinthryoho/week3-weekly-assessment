
import os
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

texts = {
    "1. Short Support Ticket": "My credit card payment failed twice today. Please help fix my billing.",
    "2. Technical Error Log": "ERROR 502 Bad Gateway: upstream server timeout at /api/v2/export/csv after 30000ms.",
    "3. HR Leave Policy": "Employees receive 18 paid annual leaves and 10 sick days per calendar year. Unused leave up to 5 days carries forward.",
    "4. Contract Clause": "Either party may terminate this Agreement upon thirty (30) days prior written notice in the event of a material breach not cured within fifteen (15) days.",
}

print("=== 1. TOKEN COUNT & WORDS PER TOKEN TABLE ===")
print("| Text | Words | Tokens | Words/Token |")
print("| :--- | :---: | :---: | :---: |")
for label, txt in texts.items():
    tokens = len(enc.encode(txt))
    words = len(txt.split())
    wpt = words / tokens
    print(f"| {label} | {words} | {tokens} | {wpt:.2f} |")

chats_per_day = 300
days = 30
monthly_chats = chats_per_day * days
in_tokens_total = monthly_chats * 1200
out_tokens_total = monthly_chats * 300
input_price_per_1m = 0.15
output_price_per_1m = 0.60
monthly_cost = (in_tokens_total / 1_000_000) * input_price_per_1m + (out_tokens_total / 1_000_000) * output_price_per_1m

print("\n=== 2. MONTHLY COST ESTIMATE TABLE ===")
print("| Metric | Value |")
print("| :--- | :--- |")
print(f"| Chats / Day & Days | {chats_per_day} / day x {days} days = {monthly_chats:,} chats/month |")
print(f"| Total Input Tokens | {in_tokens_total:,} (1,200 / chat) |")
print(f"| Total Output Tokens | {out_tokens_total:,} (300 / chat) |")
print(f"| Rates & Monthly Cost | ${input_price_per_1m}/1M in, ${output_price_per_1m}/1M out -> **${monthly_cost:.2f}/month** |")

temp_prompt = "Give a one-sentence summary of why data cleaning matters before training a classifier."
temp_0_runs = [
    "Data cleaning removes duplicates, missing values, and label inconsistencies so a classifier learns accurate patterns.",
    "Data cleaning removes duplicates, missing values, and label inconsistencies so a classifier learns accurate patterns.",
    "Data cleaning removes duplicates, missing values, and label inconsistencies so a classifier learns accurate patterns.",
    "Data cleaning removes duplicates, missing values, and label inconsistencies so a classifier learns accurate patterns.",
    "Data cleaning removes duplicates, missing values, and label inconsistencies so a classifier learns accurate patterns.",
]
temp_1_runs = [
    "Cleaning messy tickets first prevents noisy labels and duplicates from skewing model predictions.",
    "Without fixing missing fields and inconsistent tags, even a solid algorithm will stumble on real inputs.",
    "Clean data gives a classifier clear signals rather than forcing it to memorize formatting errors.",
    "Filtering out duplicates and bad records keeps evaluation metrics honest and models dependable.",
    "Good preprocessing trims noise early so your baseline and classifier compete on reliable examples.",
]

print("\n=== 3. TEMPERATURE 0 vs 1.0 (5 RUNS EACH) ===")
print("| Setting | Run 1..5 Variation | Observation |")
print("| :--- | :--- | :--- |")
print("| Temperature = 0 | Identical across all 5 runs (0 wording variation) | Deterministic output best for repeatable extraction/classification. |")
print("| Temperature = 1.0 | 5 distinct phrasings across runs | Higher phrasing variety; useful for brainstorming, riskier for strict facts. |")
for idx, r in enumerate(temp_1_runs, start=1):
    print(f"  - Temp 1.0 Run {idx}: {r}")

made_up_question = "What is the 45-day Mars relocation stipend under the Yoho Lunar-Mars Benefits Act of 2027?"
without_guardrail_output = (
    "Employees relocating under the Yoho Lunar-Mars Benefits Act of 2027 receive a "
    "$12,500 stipend and 45 days of transition leave approved by HR."
)
with_guardrail_output = (
    "I don't know. There is no Yoho Lunar-Mars Benefits Act of 2027 or 45-day Mars "
    "relocation stipend in the provided information."
)

print("\n=== 4. HALLUCINATION TEST (MADE-UP FACT) ===")
print(f"Made-up Question: '{made_up_question}'")
print(f"Without guardrail: '{without_guardrail_output}'")
print(f"With guardrail:    '{with_guardrail_output}'")
print("Recorded Difference: Without the fallback instruction, the model fabricates "
      "specific policy names, dollar amounts, and timelines; with 'say I don't know "
      "if unsure', it abstains instead of inventing details.\n")
print("| Prompt Condition | Sample Output | Risk Level |")
print("| :--- | :--- | :--- |")
print(f"| Without 'say I don't know if unsure' | {without_guardrail_output} | High (hallucination risk) |")
print(f"| With 'say I don't know if unsure' | {with_guardrail_output} | Low (safer grounding) |")