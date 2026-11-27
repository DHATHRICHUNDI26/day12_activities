
import os
import re
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from google import genai
import chromadb

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Create persistent Chroma database
chroma_client = chromadb.PersistentClient(path="./chroma_db")

collection = chroma_client.get_or_create_collection(
    name="markdown_documents",
    metadata={"hnsw:space": "cosine"}
)


# Split Markdown files into chunks
def load_and_chunk(folder):
    chunks = []
    metadatas = []
    ids = []

    for file in Path(folder).glob("*.md"):
        content = file.read_text(encoding="utf-8")

        sections = re.split(r"(?m)^#{1,6}\s+", content)

        headings = re.findall(r"(?m)^#{1,6}\s+(.+)", content)

        for index, section_text in enumerate(sections):
            if not section_text.strip():
                continue

            section_name = headings[index] if index < len(headings) else "General"

            paragraphs = section_text.split("\n\n")
            current_chunk = ""

            for paragraph in paragraphs:
                if len(current_chunk) + len(paragraph) > 1000 and current_chunk:
                    chunk_id = hashlib.sha256(
                        f"{file.name}_{section_name}_{len(ids)}".encode()
                    ).hexdigest()

                    chunks.append(current_chunk)
                    metadatas.append({
                        "source": file.name,
                        "section": section_name
                    })
                    ids.append(chunk_id)

                    current_chunk = ""

                current_chunk += paragraph + "\n"

            if current_chunk.strip():
                chunk_id = hashlib.sha256(
                    f"{file.name}_{section_name}_{len(ids)}".encode()
                ).hexdigest()

                chunks.append(current_chunk)
                metadatas.append({
                    "source": file.name,
                    "section": section_name
                })
                ids.append(chunk_id)

    return chunks, metadatas, ids


# Generate Gemini embeddings in batches
def generate_embeddings(texts):
    embeddings = []
    batch_size = 50

    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]

        response = client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch
        )

        embeddings.extend(
            [item.values for item in response.embeddings]
        )

    return embeddings


# Load documents
documents, metadatas, ids = load_and_chunk("markdown_docs")
if not documents:
    raise ValueError("No Markdown content found. Check markdown_docs folder.")

print("Total chunks:", len(documents))

if len(list(Path("markdown_docs").glob("*.md"))) != 20:
    raise ValueError("Please provide exactly 20 Markdown files.")

print("Total chunks:", len(documents))

# Generate embeddings
embeddings = generate_embeddings(documents)

print("Vector dimension:", len(embeddings[0]))

# Store in ChromaDB
collection.upsert(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)

print("Documents stored in ChromaDB!")
print("Collection count:", collection.count())


# Run 3 similarity queries with metadata filters
queries = [
    "What is machine learning?",
    "What are the applications of artificial intelligence?",
    "How does data science work?"
]

results_to_save = []

sections = list(dict.fromkeys(m["section"] for m in metadatas))

for i, query in enumerate(queries):
    query_embedding = generate_embeddings([query])[0]

    selected_section = sections[i % len(sections)]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        where={"section": selected_section}
    )

    print("\nQuery:", query)
    print("Metadata filter:", selected_section)

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        print("Source:", metadata["source"])
        print("Section:", metadata["section"])
        print("Distance:", distance)
        print("Document:", document[:150])

    results_to_save.append({
        "query": query,
        "filter": selected_section,
        "results": [
            {
                "document": doc,
                "metadata": meta,
                "distance": dist
            }
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            )
        ]
    })


# Save results
with open("query_results.json", "w", encoding="utf-8") as f:
    json.dump(results_to_save, f, indent=4)

print("\nAll query results saved!")
