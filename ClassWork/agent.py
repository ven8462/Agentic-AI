"""
LLM Comparison Mini Lab – GPT-4 vs Gemini 2.5 Flash
Goal: Compare commercial LLMs from OpenAI and Google using the same prompts.
"""

import os
import google.generativeai as genai
from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not OPENAI_API_KEY or not GOOGLE_API_KEY:
    raise SystemExit("Please set both OPENAI_API_KEY and GOOGLE_API_KEY as environment variables.")

# Initialize clients
openai_client = OpenAI(api_key=OPENAI_API_KEY)
genai.configure(api_key=GOOGLE_API_KEY)


prompts = {
    "creative": "You are a creative writing assistant skilled in crafting emotionally resonant and imaginative poetry. Your goal is to explore the intersection of technology and human experience through vivid imagery and lyrical language. Write in a warm, reflective, and slightly futuristic tone.",
    "creative_cot": """Write a short poem about artificial intelligence discovering friendship.
                    Think through this step-by-step:
                    1. First, consider what friendship means (connection, trust, understanding)
                    2. Then, imagine how an AI might first encounter or recognize friendship
                    3. Consider the contrast between AI's logical nature and friendship's emotional nature
                    4. Finally, craft verses that capture this journey of discovery
                    Show your creative process, then write the poem.""", 

    "factual": "Explain the difference between supervised and unsupervised learning.",
    "factual_cot": """Explain the difference between supervised and unsupervised learning.
                    Work through this step-by-step:
                    1. First, define what supervised learning is and what makes it "supervised"
                    2. Next, define what unsupervised learning is and what makes it "unsupervised"
                    3. Then, identify the key difference in how they use data
                    4. Finally, provide an example of each to illustrate the difference
                    Walk through each step in your explanation.""",
    "reasoning": "If all A are B, and some B are C, can we conclude that some A are C? Explain your reasoning.",
    "reasoning_cot":  """If all men are humans, and some humans are women, can we conclude that some men are women?
                    Reason through this step-by-step:
                    1. First, write down what we know as premises
                    2. Then, visualize the relationship between these sets (men, humans, women)
                    3. Next, check if the conclusion follows logically from the premises
                    4. Consider if there are any logical fallacies in the reasoning
                    5. Finally, state your conclusion and explain why
                    Show your reasoning process for each step."""
}

def query_openai(prompt):
    """Query GPT-5 (OpenAI API)"""
    response = openai_client.chat.completions.create(
        model="gpt-5",
        messages=[{"role": "system", "content": prompt}],
        temperature=1
    )
    return response.choices[0].message.content.strip()

def query_gemini(prompt):
    """Query Gemini 2.5 Flash (Google API)"""
    model = genai.GenerativeModel("gemini-2.5-flash")
    response = model.generate_content(prompt)
    return response.text.strip() if response.text else "(No response returned.)"


print("=" * 80)
print(" LLM COMPARISON LAB – GPT-5 vs Gemini 2.5 Flash")
print("=" * 80)

for label, text in prompts.items():
    print(f"\n PROMPT TYPE: {label.upper()}")
    print(f"Prompt: {text}\n")

    print(" GPT-5 Response:")
    try:
        print(query_openai(text))
    except Exception as e:
        print(f"Error querying OpenAI: {e}")

    print("\n Gemini Response:")
    try:
        print(query_gemini(text))
    except Exception as e:
        print(f"Error querying Gemini: {e}")

    print("\n" + "-" * 80)

print("\n Comparison complete! Reflect on which model performed better and why.")