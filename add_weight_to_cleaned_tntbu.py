import pandas as pd

# Load the existing cleaned_tntbu.csv
df = pd.read_csv('cleaned/cleaned_tntbu.csv')

# Define weight mappings based on Labels
weight_map = {
    'technical': (0.7, 0.3),
    'non-technical': (0.3, 0.7),
    'both': (0.5, 0.5)
}

# Apply mappings, default to (0.5, 0.5) for any other labels
df['skill_weight'] = df['Labels'].apply(lambda x: weight_map.get(x, (0.5, 0.5))[0])
df['experience_weight'] = df['Labels'].apply(lambda x: weight_map.get(x, (0.5, 0.5))[1])

# Save the updated CSV
output_path = 'weights/cleaned_tntbu_with_weights.csv'
df.to_csv(output_path, index=False)

# Display the updated DataFrame head
print("Updated cleaned_tntbu.csv with Weights:")
print(df.head())

# Provide the path for download
output_path
