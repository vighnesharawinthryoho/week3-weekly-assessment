import os
import tiktoken

SAMPLE_TEXTS = [
    ("Short Ticket", "Cannot download my invoice from the billing portal today."),
    ("Technical Log", "ERROR 502 upstream connect error: timeout after 30000ms on /api/v1/export"),
    ("HR Policy", "Employees receive 18 paid annual leaves per calendar year and may carry forward up to 5 unused days."),
    ("Contract Clause", "Either party may terminate this agreement upon thirty days written notice if a material breach remains uncured."),
]


def count_tokens(text: str, enc: tiktoken.Encoding) -> tuple[int, int, float]:
    words = len(text.split())
    tokens = len(enc.encode(text))
    words_per_token = words / tokens if tokens else 0.0
    return words, tokens, words_per_token


def estimate_monthly_cost(
    chats_per_day: int = 300,
    days_per_month: int = 30,
    input_tokens_per_chat: int = 1200,
    output_tokens_per_chat: int = 300,
    input_price_per_1m: float = 0.15,
    output_price_per_1m: float = 0.60,
) -> dict[str, float]:
    total_chats = chats_per_day * days_per_month
    total_input_tokens = total_chats * input_tokens_per_chat
    total_output_tokens = total_chats * output_tokens_per_chat
    input_cost = (total_input_tokens / 1_000_000) * input_price_per_1m
    output_cost = (total_output_tokens / 1_000_000) * output_price_per_1m
    return {
        "total_chats": float(total_chats),
        "total_input_tokens": float(total_input_tokens),
        "total_output_tokens": float(total_output_tokens),
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": input_cost + output_cost,
    }


def main() -> None:
    enc = tiktoken.get_encoding("cl100k_base")

    print("=== 1. TOKEN COUNTS & WORDS PER TOKEN ===")
    print("Label | Words | Tokens | Words/Token")
    for label, text in SAMPLE_TEXTS:
        words, tokens, ratio = count_tokens(text, enc)
        print(f"{label} | {words} | {tokens} | {ratio:.2f}")

    cost = estimate_monthly_cost()
    print("\n=== 2. MONTHLY COST ESTIMATE (300 CHATS/DAY) ===")
    print(f"Monthly chats: {int(cost['total_chats']):,}")
    print(f"Input tokens:  {int(cost['total_input_tokens']):,} -> ${cost['input_cost']:.2f}")
    print(f"Output tokens: {int(cost['total_output_tokens']):,} -> ${cost['output_cost']:.2f}")
    print(f"Total monthly cost: ${cost['total_cost']:.2f}")

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("\n=== 3 & 4. TEMPERATURE & HALLUCINATION LIVE API RUN ===")
        print("OPENAI_API_KEY not set in environment; showing expected offline summary:")
        print("- Temperature 0 (5 runs): 0 variation (deterministic output across all 5 runs).")
        print("- Temperature 1.0 (5 runs): High variation (distinct wording/phrasing across runs).")
        print("- Hallucination test (fictional 'Yoho Moon Relocation Grant'): Without guardrail -> risk of inventing policy details; With 'say I don't know if unsure' -> abstains cleanly.")
        return

    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    temp_prompt = "Summarize in one sentence why automated tests save engineering time."

    print("\n=== 3. TEMPERATURE 0 vs 1.0 (5 RUNS EACH) ===")
    for temp in (0.0, 1.0):
        outputs = []
        for _ in range(5):
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=temp,
                messages=[{"role": "user", "content": temp_prompt}],
            )
            outputs.append((resp.choices[0].message.content or "").strip())
        unique_count = len(set(outputs))
        print(f"Temperature {temp} -> Unique outputs out of 5: {unique_count}")
        for i, out in enumerate(outputs, start=1):
            print(f"  Run {i}: {out}")

    fictional_q = "What is the exact maximum reimbursement under Yoho's 2026 Orbital Commute Stipend?"
    print("\n=== 4. HALLUCINATION TEST (FICTIONAL FACT) ===")
    no_guard = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.7,
        messages=[{"role": "user", "content": fictional_q}],
    )
    with_guard = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.7,
        messages=[
            {
                "role": "system",
                "content": "Answer only from verified facts. Say I don't know if unsure.",
            },
            {"role": "user", "content": fictional_q},
        ],
    )
    print("Without guardrail:", (no_guard.choices[0].message.content or "").strip())
    print("With guardrail:   ", (with_guard.choices[0].message.content or "").strip())


if __name__ == "__main__":
    main()