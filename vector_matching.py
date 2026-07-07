import joblib
import requests
import numpy as np
import os

from dotenv import load_dotenv
from google import genai
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Load Embeddings
# ----------------------------

df = joblib.load("embeddings.pkl")


# ----------------------------
# Helper Functions
# ----------------------------

def format_timestamp(seconds):
    minutes = int(seconds // 60)
    seconds = int(seconds % 60)
    return f"{minutes:02d}:{seconds:02d}"


def question_embedding(text):
    r = requests.post(
        "http://localhost:11434/api/embeddings",
        json={
            "model": "bge-m3",
            "prompt": text
        }
    )

    return r.json()["embedding"]


# ----------------------------
# Gemini
# ----------------------------

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def ask_llm(prompt):

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text


# ----------------------------
# User Query
# ----------------------------

incoming_query = input("Ask a question: ")

query_embedding = question_embedding(incoming_query)


# ----------------------------
# Semantic Retrieval
# ----------------------------

similarities = cosine_similarity(
    np.vstack(df["embedding"]),
    [query_embedding]
).flatten()

df["similarity"] = similarities

top_chunks = (
    df[df["similarity"] > 0.65]
    .sort_values(by="similarity", ascending=False)
    .head(5)
)


# ----------------------------
# Build Context
# ----------------------------

context = ""

for _, chunk in top_chunks.iterrows():

    context += (
        f"Lecture Number: {chunk['number']}\n"
        f"Lecture Title: {chunk['title']}\n"
        f"Timestamp: {format_timestamp(chunk['start'])} - {format_timestamp(chunk['end'])}\n"
        f"Content:\n{chunk['text']}\n"
        f"{'-'*60}\n\n"
    )


# ----------------------------
# Prompt
# ----------------------------

prompt = f"""
You are an AI Teaching Assistant for a Web Development course.

Answer the student's question ONLY using the retrieved course content below.

========================
Retrieved Course Content
========================

{context}

========================
Student Question
========================

{incoming_query}

========================
Instructions
========================

1. Answer ONLY using the retrieved course content.

2. If the answer is available:
   - Explain it clearly in a beginner-friendly way.
   - Mention the lecture number.
   - Mention the lecture title.
   - Mention the timestamp in MM:SS format.
   - Combine information from multiple chunks if needed.

3. If the retrieved context is insufficient, reply:
   "The retrieved course material does not contain enough information to answer this question."

4. If the question is unrelated to this course, reply:
   "I can only answer questions related to this Web Development course."

5. Do NOT hallucinate or use outside knowledge.

6. End your response with:

Where to learn this:
- Lecture Number:
- Lecture Title:
- Timestamp:

Respond in a friendly teaching style.
"""


# ----------------------------
# Generate Answer
# ----------------------------

answer = ask_llm(prompt)

print("\n" + "=" * 80)
print(answer)
print("=" * 80)