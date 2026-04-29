import pandas as pd
from sentence_transformers import SentenceTransformer

# Load the pre-trained model
model = SentenceTransformer("all-mpnet-base-v2")

# Load cleaned skill data
cleaned_skill2vec_df = pd.read_csv("cleaned/cleaned_skill2vec.csv")

# Generate embeddings for skills
skill_embeddings = model.encode(cleaned_skill2vec_df["skill"].tolist(), show_progress_bar=True)

# Save skill embeddings
pd.DataFrame(skill_embeddings).to_csv("embeddings/skill_embeddings.csv", index=False)
print(f"Skill embeddings saved to embeddings/skill_embeddings.csv. Shape: {skill_embeddings.shape}")

print("Embeddings generation complete.")

