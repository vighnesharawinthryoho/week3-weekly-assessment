
import tiktoken

enc = tiktoken.get_encoding("cl100k_base")

texts = {
    "1. Short Support Ticket": "My credit card payment failed twice today. Please help fix my billing.",
    "2. Technical Error Log": "ERROR 502 Bad Gateway: upstream server timeout at /api/v2/export/csv after 30000ms.",
    "3. HR Leave Policy": "Employees receive 18 paid annual leaves and 10 sick days per calendar year. Unused leave up to 5 days carries forward.",
    "4. Contract Clause": "Either party may terminate this Agreement upon thirty (30) days prior written notice in the event of a material breach not cured within fifteen (15) days."
}

print("=== 1. TOKEN COUNT & WORDS PER TOKEN ===")
for label, txt in texts.items():
    tokens = len(enc.encode(txt))
    words = len(txt.split())
    wpt = words / tokens
    print(f"{label}: {words} words | {tokens} tokens | {wpt:.2f} words/token")

chats_per_day = 300
days = 30
monthly_chats = chats_per_day * days
in_tokens_total = monthly_chats * 1200
out_tokens_total = monthly_chats * 300

input_price_per_1m = 0.15
output_price_per_1m = 0.60

monthly_cost = (in_tokens_total / 1_000_000) * input_price_per_1m + (out_tokens_total / 1_000_000) * output_price_per_1m
print("\n=== 2. MONTHLY COST ESTIMATE ===")
print(f"Monthly chats: {monthly_chats:,} | Input tokens: {in_tokens_total:,} | Output tokens: {out_tokens_total:,}")
print(f"Estimated Monthly Cost (@ ${input_price_per_1m}/1M in, ${output_price_per_1m}/1M out): ${monthly_cost:.2f}")
