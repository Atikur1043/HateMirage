import os
import re
import json
import time
import pandas as pd
from tqdm import tqdm
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ────────────────────────────────────────────────────────────
# API & Model Configuration
# ────────────────────────────────────────────────────────────
API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=API_KEY)

# Officially supported on Groq Free Plan (30 RPM, 1K RPD, 8K TPM, 200K TPD + Prompt Caching)
# If you hit the 200K TPD cap, switch to "openai/gpt-oss-20b" or "qwen/qwen3.8-27b" and re-run to resume.
MODEL_ID = "openai/gpt-oss-20b"
print(f"[OK] Using model: {MODEL_ID}")

# ────────────────────────────────────────────────────────────
# Load Training Data for Few-Shot Retrieval
# ────────────────────────────────────────────────────────────
train_df = pd.read_excel("Development Phase/Train.xlsx")
train_df = train_df[["Index", "Comments", "Target", "Intent", "Implication"]].dropna(
    subset=["Comments", "Intent", "Implication"]
)
train_df["Comments"] = train_df["Comments"].astype(str).str.strip()
train_df["Intent"] = train_df["Intent"].astype(str).str.strip()
train_df["Implication"] = train_df["Implication"].astype(str).str.strip()
train_df["Target"] = train_df["Target"].fillna("Unspecified").astype(str).str.strip()
print(f"[OK] Loaded {len(train_df)} training examples for few-shot retrieval.")

# ────────────────────────────────────────────────────────────
# Load RAG Reference Data for Context
# ────────────────────────────────────────────────────────────
rag_docs = []
rag_path = "Starter-Kit/source_docs/RAG_Reference_Data.jsonl"
if os.path.exists(rag_path):
    with open(rag_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            rag_docs.append(item)
    print(f"[OK] Loaded {len(rag_docs)} RAG reference documents.")

# ────────────────────────────────────────────────────────────
# Static System Prompt (Cached by Groq to save TPM/TPD quota)
# ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert NLP annotator analyzing hateful comments driven by fake narratives. Given a comment, explain its Intent and Implication.

CRITICAL INSTRUCTIONS:
1. Be specific: Use exact names, entities, events, or groups from the comment (e.g., "Tablighi Jamaat", "Shahrukh Khan", "China", "QUINT", "COVID-19").
2. DO NOT use generic phrases like "a specific religious group" or "a certain media organization" — name the entity directly.
3. Keep each answer concise, direct, and ONE clear sentence.
4. Intent: The direct motive or purpose behind the comment regarding the specific entities.
5. Implication: The direct real-world consequence, inferred message, or social impact of the comment.
6. Match the tone, length, and phrasing style of the examples provided.

Output strictly in this exact two-line format (no extra text):
Intent: <one sentence>
Implication: <one sentence>"""

# ────────────────────────────────────────────────────────────
# Lightweight Keyword-Based Few-Shot & RAG Retrievers
# ────────────────────────────────────────────────────────────
STOPWORDS = {
    'the','a','an','is','are','was','were','be','been','being','have','has','had',
    'do','does','did','will','would','shall','should','may','might','can','could',
    'of','in','to','for','with','on','at','from','by','about','as','into','through',
    'during','before','after','above','below','between','out','off','over','under',
    'again','further','then','once','here','there','when','where','why','how','all',
    'each','every','both','few','more','most','other','some','such','no','not','only',
    'own','same','so','than','too','very','just','because','but','and','or','if','it',
    'its','this','that','these','those','i','me','my','we','our','you','your','he',
    'him','his','she','her','they','them','their','what','which','who','whom','lol',
    'like','also','even','still','already','never','always','really','much','many'
}

def get_comment_keywords(text):
    words = re.findall(r'\b[a-z]{3,}\b', text.lower())
    return set(w for w in words if w not in STOPWORDS)

# Precompute training keywords once for speed
train_keywords_list = [get_comment_keywords(c) for c in train_df["Comments"]]

def find_similar_training_examples(comment, n=3):
    """Find top-n similar training examples (n=3 keeps token usage within Free Plan 8K TPM / 200K TPD)."""
    query_kw = get_comment_keywords(comment)
    if not query_kw:
        return train_df.sample(min(n, len(train_df)))

    scores = []
    for row_kw in train_keywords_list:
        if row_kw:
            union = len(query_kw | row_kw)
            scores.append(len(query_kw & row_kw) / union if union > 0 else 0.0)
        else:
            scores.append(0.0)

    top_indices = pd.Series(scores).nlargest(n).index
    return train_df.iloc[top_indices]

def get_rag_context(comment, top_k=1):
    """Get compact RAG context (capped at 300 chars to save tokens)."""
    comment_lower = comment.lower()
    scored = []
    for doc in rag_docs:
        tags = [t.lower() for t in doc.get("tags", [])]
        topic = doc.get("topic", "").lower()
        text = doc.get("text", "")
        score = sum(2 for tag in tags if tag in comment_lower)
        if any(word in comment_lower for word in topic.split("_")):
            score += 1
        scored.append((score, text))

    scored.sort(key=lambda x: -x[0])
    contexts = [s[1] for s in scored[:top_k] if s[0] > 0]
    return " ".join(contexts)[:300] if contexts else ""

def build_user_prompt(comment, examples_df, rag_context=""):
    few_shot_block = ""
    for _, ex in examples_df.iterrows():
        ex_comment = str(ex["Comments"]).strip()[:140]
        ex_intent = str(ex["Intent"]).strip()
        ex_impl = str(ex["Implication"]).strip()
        few_shot_block += (
            f'Comment: "{ex_comment}"\n'
            f"Intent: {ex_intent}\n"
            f"Implication: {ex_impl}\n\n"
        )

    context_block = f"Context: {rag_context}\n\n" if rag_context else ""

    return (
        f"{context_block}"
        f"Examples:\n{few_shot_block}"
        f'Comment: "{comment.strip()[:500]}"\n'
        f"Intent:"
    )

# ────────────────────────────────────────────────────────────
# Rate-Limit Wait Time Parser
# ────────────────────────────────────────────────────────────
def parse_wait_seconds(error_msg, default_wait=15.0):
    """Parse wait durations like '12m30.5s', '45.2s', or '1h2m3s' from Groq 429 messages."""
    match = re.search(r'try again in\s+(?:(\d+)h)?(?:(\d+)m)?([\d\.]+)s', error_msg, re.IGNORECASE)
    if match:
        hours = int(match.group(1) or 0)
        mins = int(match.group(2) or 0)
        secs = float(match.group(3) or 0)
        return hours * 3600 + mins * 60 + secs + 1.5
    return default_wait

# ────────────────────────────────────────────────────────────
# API Call with Proper Error Reporting (Never poisons CSV with "None")
# ────────────────────────────────────────────────────────────
class DailyQuotaExceeded(Exception):
    pass

def extract_intent_and_implication(text, max_retries=5):
    if not isinstance(text, str) or not text.strip():
        return "None", "None"

    examples = find_similar_training_examples(text, n=3)
    rag_context = get_rag_context(text, top_k=1)
    user_prompt = build_user_prompt(text, examples, rag_context)

    for attempt in range(max_retries):
        try:
            kwargs = {
                "model": MODEL_ID,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                "temperature": 0.0,
                "max_completion_tokens": 350,
            }
            if "gpt-oss" in MODEL_ID:
                kwargs["reasoning_effort"] = "low"

            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content if response.choices else None

            if content and content.strip():
                out = content.strip()
                # Handle case where model continues directly after "Intent:"
                if not re.search(r'^Intent:', out, re.IGNORECASE):
                    out = "Intent: " + out

                intent_match = re.search(r'Intent:\s*(.*?)(?=\nImplication:|$)', out, re.IGNORECASE | re.DOTALL)
                imp_match = re.search(r'Implication:\s*(.*)', out, re.IGNORECASE | re.DOTALL)

                intent = re.sub(r'\s*\n.*', '', intent_match.group(1)).strip() if intent_match else None
                implication = re.sub(r'\s*\n.*', '', imp_match.group(1)).strip() if imp_match else None

                if intent and implication:
                    return intent, implication
                else:
                    print(f"  [WARN] Incomplete parse (attempt {attempt+1}/{max_retries}): {out[:120]}")
                    time.sleep(3)
            else:
                print(f"  [WARN] Empty response (attempt {attempt+1}/{max_retries})")
                time.sleep(3)

        except Exception as e:
            error_msg = str(e)
            print(f"  [ERR] Attempt {attempt+1}/{max_retries}: {error_msg[:180]}")

            if "429" in error_msg or "rate_limit" in error_msg.lower() or "RESOURCE_EXHAUSTED" in error_msg:
                wait_time = parse_wait_seconds(error_msg, default_wait=15.0 * (attempt + 1))
                if wait_time > 180 or "tokens per day" in error_msg.lower() or "TPD" in error_msg:
                    raise DailyQuotaExceeded(
                        f"Daily quota reached ({wait_time:.0f}s wait). Saving progress and stopping."
                    )
                print(f"  [RATE LIMIT] Waiting {wait_time:.1f}s...")
                time.sleep(wait_time)
            elif "401" in error_msg or "403" in error_msg or "404" in error_msg or "model_decommissioned" in error_msg:
                raise RuntimeError(f"Fatal API/Model Error: {error_msg}")
            else:
                time.sleep(5)

    # Return None on failure so row is NOT saved as "None" string and will be retried on resume
    return None, None

# ────────────────────────────────────────────────────────────
# Load Dataset & Run (With Safe Resume Support)
# ────────────────────────────────────────────────────────────
input_file = "Development Phase/Val-for-dev.xlsx"
output_file = "task_b_val.csv"

df = pd.read_excel(input_file)
id_col = df.columns[0]
comment_col = "Comments"

print(f"Loaded {len(df)} rows. ID column: '{id_col}', Comment column: '{comment_col}'")

if os.path.exists(output_file):
    out_df = pd.read_csv(output_file, keep_default_na=True, na_values=["None", "none", ""])
    if "Intent_Pred" in out_df.columns and "Implication_Pred" in out_df.columns:
        df = df.merge(out_df[[id_col, "Intent_Pred", "Implication_Pred"]], on=id_col, how="left")
        processed_count = (df["Intent_Pred"].notna() & df["Implication_Pred"].notna()).sum()
        print(f"[RESUME] Found {processed_count} valid already-processed rows.")
    else:
        df["Intent_Pred"] = pd.NA
        df["Implication_Pred"] = pd.NA
else:
    df["Intent_Pred"] = pd.NA
    df["Implication_Pred"] = pd.NA

print(f"\nStarting Intent & Implication generation for {len(df)} comments...")

try:
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
        if pd.notna(row.get("Intent_Pred")) and pd.notna(row.get("Implication_Pred")):
            continue

        intent, implication = extract_intent_and_implication(row[comment_col])
        if intent is not None and implication is not None:
            df.at[idx, "Intent_Pred"] = intent
            df.at[idx, "Implication_Pred"] = implication

        # Save incrementally every 5 rows
        if idx % 5 == 0:
            df[[id_col, "Intent_Pred", "Implication_Pred"]].to_csv(output_file, index=False)

        # Stay safely under 8,000 TPM (~15 RPM * ~450 tokens/call)
        time.sleep(4.0)

except DailyQuotaExceeded as dq:
    print(f"\n[PAUSED] {dq}")
    print("Tip: Switch MODEL_ID to 'openai/gpt-oss-20b' or 'qwen/qwen3.8-27b' and re-run to finish remaining rows.")
except KeyboardInterrupt:
    print("\n[STOPPED] Interrupted by user. Saving current progress...")

# Final Save
output_df = df[[id_col, "Intent_Pred", "Implication_Pred"]]
output_df.to_csv(output_file, index=False)

done_count = (df["Intent_Pred"].notna() & df["Implication_Pred"].notna()).sum()
print(f"\n[OK] Saved progress to {output_file} ({done_count} / {len(df)} completed)")
print("\nSample predictions:")
for i in range(min(5, len(df))):
    print(f"  [{df[id_col].iloc[i]}]")
    print(f"    Intent:      {df['Intent_Pred'].iloc[i]}")
    print(f"    Implication: {df['Implication_Pred'].iloc[i]}")