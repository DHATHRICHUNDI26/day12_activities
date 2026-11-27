
import os
import json
import hashlib
from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

CACHE_FILE = "embedding_cache.json"
OUTPUT_FILE = "embeddings_output.json"


def embed(texts):
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r") as f:
            cache = json.load(f)
    else:
        cache = {}

    hashes = {
        text: hashlib.sha256(text.encode()).hexdigest()
        for text in texts
    }

    missing = list(dict.fromkeys(
        text for text in texts if hashes[text] not in cache
    ))

    batch_size = 50

    for i in range(0, len(missing), batch_size):
        batch = missing[i:i + batch_size]

        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch
        )

        for text, item in zip(batch, response.embeddings):
            cache[hashes[text]] = item.values

    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f)

    vectors = [cache[hashes[text]] for text in texts]

    if vectors:
        print("Vector dimension:", len(vectors[0]))

    with open(OUTPUT_FILE, "w") as f:
        json.dump(vectors, f)

    print("Embeddings saved successfully!")

    return vectors


texts = [
    "I love machine learning.",
    "Python is used for data science.",
    "Artificial intelligence is transforming technology.",
    "Machine learning helps computers learn from data."
]

vectors = embed(texts)

print("Number of embeddings:", len(vectors))
