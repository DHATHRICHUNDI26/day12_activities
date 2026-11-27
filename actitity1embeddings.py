
import os
import pandas as pd
from google import genai
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

# Activity 1: Ten sentences
sentences = [
    "I love machine learning.",
    "Artificial intelligence is interesting.",
    "I enjoy studying AI.",
    "The weather is sunny today.",
    "It is raining outside.",
    "Python is a programming language.",
    "I write code using Python.",
    "I like building software applications.",
    "Machine learning helps computers learn.",
    "The sky is clear and blue."
]

# Activity 2: Refund and reimbursement
sentences1 = [
    "I requested a refund for my cancelled order.",
    "I requested reimbursement for my cancelled order."
]

# Generate embeddings for ten sentences
response = client.models.embed_content(
    model="gemini-embedding-001",
    contents=sentences
)

embeddings = [
    item.values for item in response.embeddings
]

# Calculate similarity matrix
similarity_matrix = cosine_similarity(embeddings)

labels = [f"S{i+1}" for i in range(len(sentences))]

matrix_df = pd.DataFrame(
    similarity_matrix,
    index=labels,
    columns=labels
)

# Find closest pair
max_similarity = -1
closest_pair = None

for i in range(len(sentences)):
    for j in range(i + 1, len(sentences)):
        if similarity_matrix[i][j] > max_similarity:
            max_similarity = similarity_matrix[i][j]
            closest_pair = (i, j)

# Save ten-sentence results
matrix_df.to_csv("cosine_similarity_matrix.csv")

sentence_df = pd.DataFrame({
    "Sentence ID": labels,
    "Sentence": sentences
})

sentence_df.to_csv("sentences.csv", index=False)

with open("embeddings_results.txt", "w", encoding="utf-8") as file:
    file.write("COSINE SIMILARITY MATRIX\n\n")
    file.write(matrix_df.round(4).to_string())

    file.write("\n\nCLOSEST SENTENCE PAIR\n")
    file.write(f"\nSentence 1: {sentences[closest_pair[0]]}")
    file.write(f"\nSentence 2: {sentences[closest_pair[1]]}")
    file.write(f"\nCosine Similarity: {max_similarity:.4f}")

# Generate separate embeddings for refund sentences
response1 = client.models.embed_content(
    model="gemini-embedding-001",
    contents=sentences1
)

refund_embeddings = [
    item.values for item in response1.embeddings
]

refund_similarity = cosine_similarity(refund_embeddings)

score = refund_similarity[0][1]

# Save refund comparison
with open("refund_similarity_results.txt", "w", encoding="utf-8") as file:
    file.write("REFUND vs REIMBURSEMENT\n")
    file.write(f"\nSentence 1: {sentences1[0]}")
    file.write(f"\nSentence 2: {sentences1[1]}")
    file.write(f"\nCosine Similarity: {score:.4f}")

# Display results
print("\nCOSINE SIMILARITY MATRIX")
print(matrix_df.round(4))

print("\nCLOSEST PAIR")
print(sentences[closest_pair[0]])
print(sentences[closest_pair[1]])
print("Similarity:", round(max_similarity, 4))

print("\nREFUND vs REIMBURSEMENT")
print("Sentence 1:", sentences1[0])
print("Sentence 2:", sentences1[1])
print("Similarity:", round(score, 4))

print("\nResults saved successfully.")
