
from pathlib import Path

folder = Path("markdown_docs")
folder.mkdir(exist_ok=True)

topics = [
    ("Machine Learning", "Machine learning enables computers to learn patterns from data without being explicitly programmed."),
    ("Artificial Intelligence", "Artificial intelligence allows machines to perform tasks that normally require human intelligence."),
    ("Deep Learning", "Deep learning uses neural networks with multiple layers to learn complex patterns."),
    ("Python", "Python is a popular programming language used in automation, data science, and machine learning."),
    ("Data Science", "Data science involves collecting, processing, analyzing, and interpreting data."),
    ("Natural Language Processing", "Natural language processing helps computers understand and process human language."),
    ("Computer Vision", "Computer vision enables machines to analyze and understand images and videos."),
    ("Neural Networks", "Neural networks are computational models inspired by the structure of the human brain."),
    ("Supervised Learning", "Supervised learning trains models using labeled datasets."),
    ("Unsupervised Learning", "Unsupervised learning discovers hidden patterns in unlabeled data."),
    ("Reinforcement Learning", "Reinforcement learning trains agents through rewards and penalties."),
    ("Data Preprocessing", "Data preprocessing cleans and transforms raw data before machine learning."),
    ("Model Evaluation", "Model evaluation measures performance using accuracy, precision, recall, and F1 score."),
    ("Feature Engineering", "Feature engineering creates useful input variables to improve machine learning models."),
    ("Data Visualization", "Data visualization presents information through charts, graphs, and plots."),
    ("Cloud Computing", "Cloud computing provides computing resources through internet-based services."),
    ("Big Data", "Big data refers to extremely large datasets that require specialized processing techniques."),
    ("Generative AI", "Generative AI creates new content such as text, images, and code."),
    ("MLOps", "MLOps automates machine learning deployment, monitoring, and maintenance."),
    ("Vector Databases", "Vector databases store embeddings and support similarity searches based on semantic meaning.")
]

for i, (title, description) in enumerate(topics, start=1):
    content = f"""# {title}

## Introduction

{description}

## Applications

This technology is widely used in modern software systems and data-driven applications.
It helps organizations improve automation, efficiency, and decision-making.
"""

    (folder / f"file{i}.md").write_text(content, encoding="utf-8")

print("20 Markdown files created successfully!")
