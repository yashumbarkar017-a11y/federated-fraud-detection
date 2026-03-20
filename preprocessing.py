import pandas as pd
import numpy as np

print("🚀 Preprocessing started...")

# ==============================
# LOAD DATA
# ==============================
train_identity = pd.read_csv('train_identity.csv')
test_identity = pd.read_csv('test_identity.csv')
train_transaction = pd.read_csv('train_transaction.csv')
test_transaction = pd.read_csv('test_transaction.csv')

print("✅ Files loaded successfully!")

# ==============================
# MERGE DATA
# ==============================
train = train_transaction.merge(train_identity, on='TransactionID', how='left')
test = test_transaction.merge(test_identity, on='TransactionID', how='left')

print("Merged train shape:", train.shape)
print("Merged test shape:", test.shape)

# Separate target
y = train['isFraud']
train = train.drop(columns=['isFraud'])

# ==============================
# PLAN A
# ==============================
print("\n===== PLAN A START =====")

# 1. Drop columns with >80% missing
missing = train.isnull().mean()
drop_cols = missing[missing > 0.8].index

train = train.drop(columns=drop_cols)
test = test.drop(columns=[c for c in drop_cols if c in test.columns])

print(f"✅ Dropped columns: {len(drop_cols)}")

# ==============================
# 2. Mean imputation (<20% missing)
# ==============================
missing = train.isnull().mean()
low_missing = missing[(missing > 0) & (missing < 0.2)].index

for col in low_missing:
    if col not in test.columns:
        continue
    
    if pd.api.types.is_numeric_dtype(train[col]):
        mean_val = train[col].mean()
        train[col] = train[col].fillna(mean_val)
        test[col] = test[col].fillna(mean_val)

print("✅ Mean imputation done")

# ==============================
# 3. Handle remaining missing
# ==============================
for col in train.columns:
    
    if col not in test.columns:
        continue

    if train[col].isnull().sum() > 0:
        
        # Numeric → median
        if pd.api.types.is_numeric_dtype(train[col]):
            median_val = train[col].median()
            train[col] = train[col].fillna(median_val)
            test[col] = test[col].fillna(median_val)
        
        # Categorical → "Unknown"
        else:
            train[col] = train[col].fillna("Unknown")
            test[col] = test[col].fillna("Unknown")

print("✅ Remaining missing values handled")

# Add target back
train['isFraud'] = y

# ==============================
# SAVE FILES
# ==============================
train.to_csv("train_planA.csv", index=False)
test.to_csv("test_planA.csv", index=False)

print("💾 Files saved:")
print(" - train_planA.csv")
print(" - test_planA.csv")

print("🎉 Preprocessing completed successfully!")