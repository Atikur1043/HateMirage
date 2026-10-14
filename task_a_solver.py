import os
import re
import time
import pandas as pd
from tqdm import tqdm
from groq import Groq
from dotenv import load_dotenv
    
# Load environment variables from .env file
load_dotenv()

# 1. Add your API key here
API_KEY = os.getenv("GROQ_API_KEY")
client = Groq(api_key=API_KEY)

# 2. Choose the model (gemini-3.5-flash is the currently available flash model)
MODEL_ID = "qwen/qwen3.8-27b"
print(f"[OK] Using model: {MODEL_ID}")

# 4. Explicit Prompt to prevent the model from being overly cautious
prompt_tmpl = """You are an expert NLP annotator for target entity extraction in text.

Task: Extract the primary targeted entity or community from the comment.

Rules:
1. Capitalize the target entity (use Title Case / capitalize initial letters, e.g., "Mosques", "Congregation", "Tablighi Jamaat").
2. Do NOT include articles like "the", "a", or "an".
3. Extract the FULL multi-word entity or name without truncating (e.g., extract "Shahrukh Khan" instead of "Shahrukh").
4. Output "None" ONLY if there is no target entity mentioned.

Examples:
Comment: "The congregation spread corona to so many states."
Target: Congregation

Comment: "This QUINT will never change, lol"
Target: QUINT

Comment: "They are attacking mosques across the area."
Target: Mosques

Comment: "Shahrukh is posting about the event."
Target: Shahrukh Khan

Comment: {}
Target:"""

# Load dataset — Val-for-dev.xlsx has columns: Index, Comments
df = pd.read_excel("Development Phase/Val-for-dev.xlsx")
id_col = df.columns[0]  # "Index"
comment_col = "Comments"  # The actual column name in the dataset

print(f"Loaded {len(df)} rows. ID column: '{id_col}', Comment column: '{comment_col}'")
print(f"Sample comment: {str(df[comment_col].iloc[0])[:80]}...")

def clean_span(text):
    if not text or text.lower() == "none":
        return "None"
    
    # Strip leading articles (The, A, An) case-insensitively
    text = re.sub(r'^(the|a|an)\s+', '', text, flags=re.IGNORECASE)
    
    # Strip stray punctuation from edges
    text = text.strip(' .,\'"!-[]()')
    
    return text if text else "None"

def extract_target(text, max_retries=3):
    """Extract the target from a comment using the Gemini API with retry logic."""
    if not isinstance(text, str) or not text.strip():
        return "None"

    for attempt in range(max_retries):
        try:
            safe_text = text.strip()[:2500]
            response = client.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "user", "content": prompt_tmpl.format(safe_text)}
                ],
                temperature=0.0,
                max_tokens=100,
            )

            # Check if the response has text
            if response.choices and response.choices[0].message.content:
                out = response.choices[0].message.content.strip()
                # Clean up common prefixes the model might add
                out = out.replace('"', '').replace("'", '')
                if out.lower().startswith("target:"):
                    out = out[7:].strip()
                return clean_span(out)
            else:
                # Model blocked or empty response
                print(f"  [WARN] Empty response for '{text[:30]}...' (attempt {attempt+1})")
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue
                return "None"

        except Exception as e:
            error_msg = str(e)
            print(f"  [ERR] API Error (attempt {attempt+1}/{max_retries}): {error_msg[:100]}")
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg or "503" in error_msg:
                # Rate limited or overloaded — wait longer
                wait_time = 10 * (attempt + 1)
                print(f"     Rate limited. Waiting {wait_time}s...")
                time.sleep(wait_time)
            elif attempt < max_retries - 1:
                time.sleep(5)
            else:
                return "None"

    return "None"


print(f"\nStarting target extraction for {len(df)} comments...")
tqdm.pandas(desc="Extracting targets")

results = []
for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
    target = extract_target(row[comment_col])
    results.append(target)
    # Respect free-tier rate limits (15 RPM = 1 request per 4 seconds)
    time.sleep(4)

df["Target_Pred"] = results

# Save only the required columns: Index and Target_Pred
output_df = df[[id_col, "Target_Pred"]]
output_df.to_csv("task_a_val.csv", index=False)

# Print summary
none_count = (df["Target_Pred"] == "None").sum()
print(f"\n[OK] Extraction complete! Output saved to task_a_val.csv")
print(f"   Total: {len(df)}, Extracted: {len(df) - none_count}, None: {none_count}")
print(f"\nSample predictions:")
print(output_df.head(10).to_string(index=False))