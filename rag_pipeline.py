print("Loading libraries...")

import pandas as pd
import numpy as np
import faiss

from sentence_transformers import SentenceTransformer
from transformers import pipeline

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded")

print("Loading lightweight LLM...")

generator = pipeline(
    "text-generation",
    model="distilgpt2"
)

print("LLM Loaded")

# Load dataset
df = pd.read_csv(
    "govt_scheme_beneficiaries_10000.csv"
).head(50)

print("Dataset Loaded")

# Fill missing values
df = df.fillna("Unknown")

# Create combined text
df["combined"] = (
    "Age " + df["age"].astype(str) +
    " Income " + df["annual_income_rs"].astype(str) +
    " Occupation " + df["occupation"].astype(str) +
    " State " + df["state"].astype(str) +
    " Category " + df["social_category"].astype(str) +
    " Scheme " + df["scheme_applied"].astype(str) +
    " Status " + df["application_status"].astype(str)
)

# Convert to list
documents = df["combined"].tolist()

print("Creating embeddings...")

embeddings = embedding_model.encode(documents)

print("Embeddings Ready")

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(embeddings))

print("FAISS Ready")


# Retrieval function
def retrieve_data(query, k=3):

    query_embedding = embedding_model.encode([query])

    D, I = index.search(
        np.array(query_embedding),
        k
    )

    context = []

    for idx in I[0]:

        row = df.iloc[idx]

        context.append(
            f"""
Scheme: {row['scheme_applied']}
Occupation: {row['occupation']}
Income: {row['annual_income_rs']}
State: {row['state']}
Category: {row['social_category']}
Status: {row['application_status']}
"""
        )

    return "\n".join(context)


# RAG generation function
def generate_response(query):

    context = retrieve_data(query)

    prompt = f"""
You are an AI Government Scheme Assistant.

User Query:
{query}

Similar Applicants:
{context}

Suggest the best government schemes.
Explain why the user may qualify.
Give useful advice.
"""

    response = generator(
        prompt,
        max_length=150,
        num_return_sequences=1
    )

    return response[0]["generated_text"]