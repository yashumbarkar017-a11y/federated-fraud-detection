import pandas as pd
import numpy as np
import os

print("🚀 Distributing data...")

df = pd.read_csv("train_pca_smote.csv")

# Shuffle data
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Split manually (SAFE way)
split_size = len(df) // 3

df1 = df.iloc[:split_size]
df2 = df.iloc[split_size:2*split_size]
df3 = df.iloc[2*split_size:]

# Create folders
os.makedirs("bank_A", exist_ok=True)
os.makedirs("bank_B", exist_ok=True)
os.makedirs("bank_C", exist_ok=True)

# Save files
df1.to_csv("bank_A/data.csv", index=False)
df2.to_csv("bank_B/data.csv", index=False)
df3.to_csv("bank_C/data.csv", index=False)

print("✅ Data distributed successfully!")