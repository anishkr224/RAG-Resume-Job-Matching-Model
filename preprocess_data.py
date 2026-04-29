import pandas as pd
import numpy as np

def clean_skill2vec(file_path):
    unique_skills = set()
    # Read the CSV in chunks to save memory
    for chunk in pd.read_csv(file_path, header=None, chunksize=1000, low_memory=False):
        # We are interested in columns from index 2 onwards (skills)
        max_col_idx = chunk.shape[1]
        for col_idx in range(2, max_col_idx):
            # Extract skills, convert to string, lowercase, strip spaces, and add to set
            skills_in_col = (chunk.iloc[:, col_idx].dropna().astype(str).str.lower().str.strip().str.replace(r'[^\w\s+#]', '', regex=True))
            unique_skills.update(skills_in_col[skills_in_col != ''].tolist())
    return pd.DataFrame(list(unique_skills), columns=['skill'])

def clean_tntbu(df):
    # Convert all string columns to lowercase and strip spaces
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.lower().str.strip()
    return df

# Load datasets
tntbu_df = pd.read_csv('datasets/tntbu.csv')

# Clean skill2vec.csv
cleaned_skill2vec_df = clean_skill2vec('datasets/skill2vec.csv')
cleaned_skill2vec_df.to_csv('cleaned/cleaned_skill2vec.csv', index=False)
print(f'Cleaned skill2vec.csv saved to cleaned/cleaned_skill2vec.csv. Shape: {cleaned_skill2vec_df.shape}')

# Clean tntbu.csv
cleaned_tntbu_df = clean_tntbu(tntbu_df)
cleaned_tntbu_df.to_csv('cleaned/cleaned_tntbu.csv', index=False)
print(f'Cleaned tntbu.csv saved to cleaned/cleaned_tntbu.csv. Shape: {cleaned_tntbu_df.shape}')


# Display head of cleaned dataframes
print('\nCleaned skill2vec_df head:')
print(cleaned_skill2vec_df.head())

print('\nCleaned tntbu_df head:')
print(cleaned_tntbu_df.head())