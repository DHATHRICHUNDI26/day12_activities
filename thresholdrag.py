
import os
import re
from pathlib import Path

import chromadb
from google import genai
from dotenv import load_dotenv


load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
MAX_DISTANCE = 0.35
db = chromadb.PersistentClient(path="./chroma_db")

collection = db.get_or_create_collection(
    name="rag_documents",
    metadata={"hnsw:space": "cosine"}
)


# Generate embeddings using Gemini
def embed(texts):
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts
    )

    return [item.values for item in response.embeddings]


#  Indexing
def ingest():
    documents = []
    metadatas = []
    ids = []

    for file in Path("markdown_docs").glob("*.md"):
        content = file.read_text(encoding="utf-8")

        sections = re.split(r"(?m)^#{1,6}\s+", content)
        headings = re.findall(r"(?m)^#{1,6}\s+(.+)", content)

        for index, section in enumerate(sections):
            if not section.strip():
                continue

            section_name = (
                headings[index]
                if index < len(headings)
                else "General"
            )

            chunk_id = f"{file.stem}_{index}"

            documents.append(section.strip())
            metadatas.append({
                "source": file.name,
                "section": section_name
            })
            ids.append(chunk_id)

    if not documents:
        raise ValueError("No Markdown content found!")

    embeddings = embed(documents)

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("Indexing completed!")
    print("Total chunks:", len(documents))


# Retrieval
def retrieve(query, k=3):
    query_embedding = embed([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=k
    )

    retrieved = []

    for doc_id, document, metadata in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0]
    ):
        retrieved.append({
            "id": doc_id,
            "document": document,
            "metadata": metadata
        })

    return retrieved


# Stage 3: Generation
def answer(question):

    query_embedding = embed([question])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    relevant_chunks = []

    for doc, metadata, distance in zip(
        documents, metadatas, distances
    ):
        if distance <= MAX_DISTANCE:
            relevant_chunks.append(
                f"Source: {metadata['source']}\n{doc}"
            )

    if not relevant_chunks:
        return "I don't know. The provided documents do not contain sufficiently relevant information."

    context = "\n\n".join(relevant_chunks)

    prompt = f"""
    Answer the question using only the provided context.

    If the answer is not available in the context,
    say "I don't know".

    Include the source filename as a citation.

    Context:
    {context}

    Question:
    {question}
    """

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text
    results = retrieve(query)

    context = ""

    for item in results:
        context += (
            f"\nSource ID: {item['id']}\n"
            f"Content: {item['document']}\n"
        )

    prompt = f"""
    Answer the question using only the provided context.

    If the answer is not available in the context,
    say that the information is not available.

    Cite the source chunk IDs used in your answer.

    Context:
    {context}

    Question:
    {query}
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


# Run the RAG application
if __name__ == "__main__":

    ingest()

    test_questions = [
    "Who won the FIFA World Cup in 2022?",
    "What is the capital of Japan?"
]

for question in test_questions:
    print("\nQuestion:", question)
    print("Answer:", answer(question))

    print("\nQuestion:", question)

    print("\nRetrieved chunks:")
    results = retrieve(question)

    for item in results:
        print("Chunk ID:", item["id"])
        print("Source:", item["metadata"]["source"])

    print("\nGenerated answer:")
    print(answer(question))
