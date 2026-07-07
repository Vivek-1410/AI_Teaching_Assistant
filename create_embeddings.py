import requests
import os
import json
import pandas as pd
import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity 

def create_embeddings(text_list, batch_size=5):
    all_embeddings = []

    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]

        print(
            f"    Batch {i//batch_size + 1}/"
            f"{(len(text_list)-1)//batch_size + 1}"
        )

        r = requests.post(
            # https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings
            "http://localhost:11434/api/embed",
            json={
                "model": "bge-m3",
                "input": batch
            }
        )

        if r.status_code != 200:
            print(f"ERROR in batch {i}")
            print(r.json())
            continue

        response = r.json()

        if "embeddings" not in response:
            print(f"No embeddings returned in batch {i}")
            print(response)
            continue

        all_embeddings.extend(response["embeddings"])

    return all_embeddings


jsons = sorted(os.listdir("jsons"))

my_dicts = []
chunk_id = 0

for json_file in jsons:

    with open(f"jsons/{json_file}", encoding="utf-8") as f:
        content = json.load(f)

    print(f"\nCreating embeddings for {json_file}")

    texts = [c["text"] for c in content["chunks"]]

    embeddings = create_embeddings(texts, batch_size=5)

    print(
        f"Chunks: {len(content['chunks'])}, "
        f"Embeddings: {len(embeddings)}"
    )

    if len(embeddings) != len(content["chunks"]):
        print(f"Skipping {json_file} due to mismatch")
        continue

    for i, chunk in enumerate(content["chunks"]):
        chunk["chunk_id"] = chunk_id
        chunk["embedding"] = embeddings[i]

        chunk_id += 1
        my_dicts.append(chunk)

    # Save progress after every file
    joblib.dump(my_dicts, "embeddings_partial.pkl")

    print(
        f"Saved progress after {json_file} "
        f"({len(my_dicts)} chunks)"
    )

df = pd.DataFrame.from_records(my_dicts)

# Final save
joblib.dump(df, "embeddings.pkl")

print("\nSaved embeddings.pkl successfully")
print(df.head())
print(f"\nTotal chunks: {len(df)}")