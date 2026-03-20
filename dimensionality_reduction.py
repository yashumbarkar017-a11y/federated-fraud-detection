# =============================================================================
# IEEE-CIS Fraud Detection — Dimensionality Reduction + SMOTE (FINAL VERSION)
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from collections import Counter
import joblib

from imblearn.over_sampling import SMOTE

print("🚀 Starting Dimensionality Reduction Pipeline...")

# =============================================================================
# 1. LOAD DATA
# =============================================================================

train = pd.read_csv('train_features.csv')
test  = pd.read_csv('test_features.csv')

y = train['isFraud'].astype(int)
train_ids = train['TransactionID']
test_ids  = test['TransactionID']

train = train.drop(columns=['isFraud', 'TransactionID'], errors='ignore')
test  = test.drop(columns=['TransactionID'], errors='ignore')

print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Fraud Rate: {y.mean()*100:.2f}%")

# =============================================================================
# 2. PREPROCESSING (🔥 FIXED)
# =============================================================================

print("\n⚙️ Preprocessing for PCA...")

# Align columns
missing_in_test  = set(train.columns) - set(test.columns)
missing_in_train = set(test.columns) - set(train.columns)

for col in missing_in_test:
    test[col] = 999

for col in missing_in_train:
    train[col] = 999

test = test[train.columns]

# Encode categorical columns
cat_cols = train.select_dtypes(include=['object']).columns

print(f"Encoding {len(cat_cols)} categorical columns...")

for col in cat_cols:
    le = LabelEncoder()

    combined = pd.concat([train[col].astype(str), test[col].astype(str)])
    le.fit(combined)

    train[col] = le.transform(train[col].astype(str))
    test[col]  = le.transform(test[col].astype(str))

# Convert all to numeric
train = train.apply(pd.to_numeric, errors='coerce')
test  = test.apply(pd.to_numeric, errors='coerce')

# Handle missing values
train.replace([np.inf, -np.inf], np.nan, inplace=True)
test.replace([np.inf, -np.inf], np.nan, inplace=True)

train.fillna(999, inplace=True)
test.fillna(999, inplace=True)

# Scaling
scaler = StandardScaler()
train_scaled = scaler.fit_transform(train)
test_scaled  = scaler.transform(test)

print("✅ Scaling done")

# =============================================================================
# 3. PCA (DIMENSIONALITY REDUCTION)
# =============================================================================

print("\n📉 Running PCA...")

pca_full = PCA(n_components=min(200, train_scaled.shape[1]))
pca_full.fit(train_scaled)

cum_var = np.cumsum(pca_full.explained_variance_ratio_)

# Select 95% variance
n_components = np.argmax(cum_var >= 0.95) + 1

print(f"Selected components: {n_components}")
print(f"Variance covered: {cum_var[n_components-1]*100:.2f}%")

# Apply PCA
pca = PCA(n_components=n_components)

train_pca = pca.fit_transform(train_scaled)
test_pca  = pca.transform(test_scaled)

train_pca = pd.DataFrame(train_pca)
test_pca  = pd.DataFrame(test_pca)

print(f"PCA Train Shape: {train_pca.shape}")

# =============================================================================
# 4. CLASS IMBALANCE
# =============================================================================

print("\n⚖️ Class Distribution:")
print(Counter(y))

# =============================================================================
# 5. SMOTE
# =============================================================================

print("\n🔥 Applying SMOTE...")

smote = SMOTE(sampling_strategy=0.3, random_state=42)

X_resampled, y_resampled = smote.fit_resample(train_pca, y)

print("After SMOTE:", Counter(y_resampled))

# =============================================================================
# 6. SAVE FILES
# =============================================================================

print("\n💾 Saving files...")

X_resampled['isFraud'] = y_resampled
X_resampled.to_csv("train_pca_smote.csv", index=False)

test_pca['TransactionID'] = test_ids
test_pca.to_csv("test_pca.csv", index=False)

joblib.dump(scaler, "scaler.pkl")
joblib.dump(pca, "pca.pkl")

print("\n🎉 DONE SUCCESSFULLY!")
print("Files created:")
print("✔ train_pca_smote.csv")
print("✔ test_pca.csv")
print("✔ scaler.pkl")
print("✔ pca.pkl")