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
client = Groq(api_key=API_KEY)  #[cite: 12]

# 2. Choose the model (You can use the same model as Task A, or try a larger one for generation)
MODEL_ID = "qwen/qwen3.8-27b"  #[cite: 12]
print(f"[OK] Using model: {MODEL_ID}")

# 3. Explicit Prompt for dual-generation (Intent + Implication)
prompt_tmpl = """You are an expert NLP annotator analyzing hateful, offensive, or controversial social media comments.

Task: Given a comment, concisely explain the Intent behind it and its likely Implication.

Definitions:
- Intent: The author's underlying motive or goal (e.g., to spread hate, to mock a religious community, to incite violence, to spread a conspiracy theory).
- Implication: The real-world consequence or the message inferred by readers (e.g., normalizes discrimination against minorities, incites real-world violence, reinforces harmful stereotypes).

Output strictly in the following format:
Intent: <one sentence explanation>
Implication: <one sentence explanation>

Examples:
Comment: "The congregation spread corona to so many states."
Intent: To scapegoat a specific religious congregation and blame them for the spread of the virus.
Implication: Reinforces xenophobia and prejudice, potentially inciting discrimination against the targeted community.

Comment: "This QUINT will never change, lol"
Intent: To mock, dismiss, or discredit a specific media organization.
Implication: Undermines public trust in the targeted media outlet and encourages a dismissive attitude toward their reporting.

Comment: "{}"
"""

# Load dataset — Ensure this points to the correct file you are predicting on
input_file = "Development Phase/Val-for-dev.xlsx"
df = pd.read_excel(input_file)
id_col = df.columns[0]  # Usually "Index"
comment_col = "Comments"

print(f"Loaded {len(df)} rows. ID column: '{id_col}', Comment column: '{comment_col}'")
print(f"Sample comment: {str(df[comment_col].iloc[0])[:80]}...")

def extract_intent_and_implication(text, max_retries=3):
    """Extract Intent and Implication using the API with retry logic."""
    if not isinstance(text, str) or not text.strip():
        return "None", "None"

    for attempt in range(max_retries):
        try:
            safe_text = text.strip()[:2500]
            response = client.chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {"role": "user", "content": prompt_tmpl.format(safe_text)}
                ],
                temperature=0.2, # Slightly higher than 0 to allow natural phrasing, but low enough to follow structure
                max_tokens=150,
            )

            if response.choices and response.choices[0].message.content:
                out = response.choices[0].message.content.strip()
                
                # Default fallbacks
                intent = "None"
                implication = "None"
                
                # Parse the response using regex to capture everything after the labels
                intent_match = re.search(r'Intent:\s*(.*?)(?=\nImplication:|$)', out, re.IGNORECASE | re.DOTALL)
                imp_match = re.search(r'Implication:\s*(.*)', out, re.IGNORECASE | re.DOTALL)
                
                if intent_match:
                    intent = intent_match.group(1).strip()
                if imp_match:
                    implication = imp_match.group(1).strip()
                    
                return intent, implication
            else:
                print(f"  [WARN] Empty response for '{text[:30]}...' (attempt {attempt+1})")
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue
                return "None", "None"

        except Exception as e:
            error_msg = str(e)
            print(f"  [ERR] API Error (attempt {attempt+1}/{max_retries}): {error_msg[:100]}")
            if "429" in error_msg or "RESOURCE_EXHAUSTED" in error_msg or "503" in error_msg:
                wait_time = 10 * (attempt + 1)
                print(f"     Rate limited. Waiting {wait_time}s...")
                time.sleep(wait_time)
            elif attempt < max_retries - 1:
                time.sleep(5)
            else:
                return "None", "None"

    return "None", "None"

print(f"\nStarting Intent & Implication generation for {len(df)} comments...")
tqdm.pandas(desc="Generating")

results_intent = []
results_implication = []

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
    intent, implication = extract_intent_and_implication(row[comment_col])
    results_intent.append(intent)
    results_implication.append(implication)
    # Respect free-tier rate limits (15 RPM = 1 request per 4 seconds)[cite: 12]
    time.sleep(4)

df["Intent_Pred"] = results_intent
df["Implication_Pred"] = results_implication

# Save the required columns
output_df = df[[id_col, "Intent_Pred", "Implication_Pred"]]
output_df.to_csv("task_b_val.csv", index=False)

print(f"\n[OK] Generation complete! Output saved to task_b_val.csv")
print("\nSample predictions:")
for i in range(min(3, len(output_df))):
    print(f"\n[{output_df[id_col].iloc[i]}]")
    print(f"Intent:      {output_df['Intent_Pred'].iloc[i]}")
    print(f"Implication: {output_df['Implication_Pred'].iloc[i]}")