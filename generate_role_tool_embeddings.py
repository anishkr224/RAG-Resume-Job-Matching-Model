import pandas as pd
from sentence_transformers import SentenceTransformer

# Load the pre-trained model
model = SentenceTransformer("all-mpnet-base-v2")

# Load cleaned tntbu data
cleaned_tntbu_df = pd.read_csv("cleaned/cleaned_tntbu.csv")

# Generate embeddings for roles and tools
# Combine roles and tools for embedding generation, as they are related concepts
cleaned_tntbu_df["role_tool_text"] = cleaned_tntbu_df["Roles"] + " " + cleaned_tntbu_df["Tools"]
role_tool_embeddings = model.encode(cleaned_tntbu_df["role_tool_text"].tolist(), show_progress_bar=True)

# Save role and tool embeddings
pd.DataFrame(role_tool_embeddings).to_csv("embeddings/role_tool_embeddings.csv", index=False)
print(f"Role and tool embeddings saved to embeddings/role_tool_embeddings.csv. Shape: {role_tool_embeddings.shape}")

print("Embeddings generation complete.")