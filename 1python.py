# =============================================================================
# IEEE-CIS Fraud Detection — Preprocessing
# Plan A: Drop >80% missing → Mean-by-ProductID → RF Impute
# Plan B: Fill all NaN with 999
# Covers: train_identity, test_identity, train_transaction, test_transaction
# =============================================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


# =============================================================================
# 0. LOAD DATA
# =============================================================================

# Update paths if your files are in a different folder
train_identity    = pd.read_csv('train_identity.csv')
test_identity     = pd.read_csv('test_identity.csv')
train_transaction = pd.read_csv('train_transaction.csv')
test_transaction  = pd.read_csv('test_transaction.csv')

print('train_identity   :', train_identity.shape)
print('test_identity    :', test_identity.shape)
print('train_transaction:', train_transaction.shape)
print('test_transaction :', test_transaction.shape)


# =============================================================================
# 1. MERGE IDENTITY + TRANSACTION ON TransactionID
# =============================================================================

train = train_transaction.merge(train_identity, on='TransactionID', how='left')
test  = test_transaction.merge(test_identity,   on='TransactionID', how='left')

print('\nMerged train:', train.shape)
print('Merged test :', test.shape)

# Separate target before any imputation
y_train = train['isFraud'].copy()
train   = train.drop(columns=['isFraud'])

print('\nTarget distribution:')
print(y_train.value_counts(normalize=True).round(4))


# =============================================================================
# 2. HELPER — MISSING VALUE SUMMARY
# =============================================================================

def missing_summary(df, name='df'):
    miss = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    miss = miss[miss > 0]
    print(f'\n── {name}: {len(miss)} columns with missing values ──')
    print(miss.round(2).to_string())
    return miss

missing_summary(train, 'train')
missing_summary(test,  'test')


# =============================================================================
# ██████████████████████████████████████████████████████
#  PLAN A  —  Three-Stage Imputation
# ██████████████████████████████████████████████████████
# =============================================================================

print('\n' + '='*60)
print('PLAN A — Starting')
print('='*60)

# -----------------------------------------------------------------------------
# PLAN A — STAGE 1: Drop columns with >80% missing
# -----------------------------------------------------------------------------

MISSING_DROP_THRESHOLD = 0.80

def drop_high_missing(df, threshold=MISSING_DROP_THRESHOLD, name='df'):
    """
    Drop columns where the fraction of missing values exceeds `threshold`.
    Returns the cleaned dataframe and the list of dropped column names.
    """
    miss_frac    = df.isnull().mean()
    cols_to_drop = miss_frac[miss_frac > threshold].index.tolist()
    df_out       = df.drop(columns=cols_to_drop)
    print(f'{name}: dropped {len(cols_to_drop)} columns with >{threshold*100:.0f}% missing')
    if cols_to_drop:
        print('  Dropped:', cols_to_drop)
    return df_out, cols_to_drop

train_A, dropped_cols = drop_high_missing(train, name='train')
test_A  = test.drop(columns=[c for c in dropped_cols if c in test.columns])
print(f'test : dropped {len([c for c in dropped_cols if c in test.columns])} matching columns')
print(f'\nShape after Stage 1 — train: {train_A.shape}  |  test: {test_A.shape}')


# -----------------------------------------------------------------------------
# PLAN A — STAGE 2: Mean imputation grouped by ProductCD (<20% missing)
# -----------------------------------------------------------------------------

MISSING_MEAN_THRESHOLD = 0.20
PRODUCT_COL            = 'ProductCD'   # change if your column is named differently

def impute_by_product_mean(df, product_col=PRODUCT_COL,
                            threshold=MISSING_MEAN_THRESHOLD, name='df'):
    """
    For each numeric column with <threshold fraction missing,
    fill NaN with the mean of that column within the same ProductCD group.
    Falls back to the global column mean when a group has no non-null values.
    """
    df        = df.copy()
    miss_frac = df.isnull().mean()
    num_cols  = df.select_dtypes(include='number').columns.tolist()

    eligible = [
        c for c in num_cols
        if 0 < miss_frac[c] <= threshold and c != 'TransactionID'
    ]

    imputed_cols = []

    if product_col not in df.columns:
        print(f'  WARNING: "{product_col}" not found — using global mean fallback.')
        for col in eligible:
            df[col] = df[col].fillna(df[col].mean())
            imputed_cols.append(col)
    else:
        for col in eligible:
            group_mean  = df.groupby(product_col)[col].transform('mean')
            global_mean = df[col].mean()
            df[col]     = df[col].fillna(group_mean).fillna(global_mean)
            imputed_cols.append(col)

    print(f'{name}: Stage 2 imputed {len(imputed_cols)} columns by ProductID mean')
    return df, imputed_cols

train_A, stage2_cols = impute_by_product_mean(train_A, name='train')
test_A,  _           = impute_by_product_mean(test_A,  name='test')

remaining = train_A.isnull().sum()
remaining = remaining[remaining > 0]
print(f'\nColumns still missing after Stage 2: {len(remaining)}')
print(remaining.sort_values(ascending=False).head(20))


# -----------------------------------------------------------------------------
# PLAN A — STAGE 3: Encode categoricals, then RF-impute remaining NaN
# -----------------------------------------------------------------------------

def encode_categoricals(df, name='df'):
    """
    Label-encode all object/string columns.
    NaN values are preserved as NaN (not filled before encoding).
    """
    df       = df.copy()
    encoders = {}
    cat_cols = df.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
    for col in cat_cols:
        le       = LabelEncoder()
        not_null = df[col].notna()
        df.loc[not_null, col] = le.fit_transform(df.loc[not_null, col].astype(str))
        df[col]  = pd.to_numeric(df[col], errors='coerce')
        encoders[col] = le
    print(f'{name}: encoded {len(cat_cols)} categorical columns')
    return df, encoders

train_A_enc, _ = encode_categoricals(train_A, name='train')
test_A_enc,  _ = encode_categoricals(test_A,  name='test')


def rf_impute(df_train, df_test, n_estimators=50, random_state=42):
    """
    For each column that still has missing values:
      - Uses all fully-observed columns as input features.
      - Trains RandomForestRegressor (continuous) or Classifier (<=20 unique values).
      - Predicts and fills missing values in both train and test.
    """
    df_train = df_train.copy()
    df_test  = df_test.copy()

    clean_cols  = [c for c in df_train.columns
                   if df_train[c].isnull().sum() == 0 and c != 'TransactionID']
    target_cols = [c for c in df_train.columns if df_train[c].isnull().sum() > 0]

    print(f'\nRF imputation: {len(clean_cols)} input features → predicting {len(target_cols)} columns')

    for col in target_cols:
        print(f'  Imputing "{col}" ...')

        X_known   = df_train.loc[df_train[col].notna(), clean_cols]
        y_known   = df_train.loc[df_train[col].notna(), col]
        X_miss_tr = df_train.loc[df_train[col].isna(),  clean_cols]
        X_miss_te = df_test.loc[df_test[col].isna(),    clean_cols] \
                    if col in df_test.columns else None

        if len(X_known) < 10:
            print(f'    Skipped (too few known rows: {len(X_known)})')
            continue

        is_classifier = (y_known.nunique() <= 20)
        model = (RandomForestClassifier(n_estimators=n_estimators,
                                        random_state=random_state, n_jobs=-1)
                 if is_classifier else
                 RandomForestRegressor(n_estimators=n_estimators,
                                       random_state=random_state, n_jobs=-1))

        model.fit(X_known.fillna(-9999), y_known)

        if len(X_miss_tr) > 0:
            df_train.loc[df_train[col].isna(), col] = model.predict(X_miss_tr.fillna(-9999))

        if X_miss_te is not None and len(X_miss_te) > 0:
            df_test.loc[df_test[col].isna(), col] = model.predict(X_miss_te.fillna(-9999))

    print(f'\nNaN left — train: {df_train.isnull().sum().sum()}  |  test: {df_test.isnull().sum().sum()}')
    return df_train, df_test

train_A_final, test_A_final = rf_impute(train_A_enc, test_A_enc,
                                         n_estimators=50, random_state=42)

# Save Plan A
train_A_final['isFraud'] = y_train.values
train_A_final.to_csv('train_planA.csv', index=False)
test_A_final.to_csv('test_planA.csv',   index=False)
print('\nPlan A saved: train_planA.csv  |  test_planA.csv')
print('Plan A train shape:', train_A_final.shape)
print('Plan A test  shape:', test_A_final.shape)

