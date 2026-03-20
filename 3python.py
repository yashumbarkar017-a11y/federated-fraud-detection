# =============================================================================
# IEEE-CIS Fraud Detection — Dimensionality Reduction + Class Balancing
#
# Sections:
#   1. Load feature-engineered data
#   2. Preprocessing for PCA  (encode cats, scale numerics)
#   3. PCA — variance analysis + optimal component selection
#   4. Apply PCA transform
#   5. Class imbalance analysis
#   6. SMOTE oversampling on PCA-reduced data
#   7. Save outputs
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.decomposition import PCA
from collections import Counter

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'imbalanced-learn', '-q'])
    from imblearn.over_sampling import SMOTE


# =============================================================================
# 1. LOAD DATA
# =============================================================================

print('Loading data ...')
train = pd.read_csv('train_features.csv')
test  = pd.read_csv('test_features.csv')

# Separate target and ID
y          = train['isFraud'].copy().astype(int)
train_ids  = train['TransactionID'].copy()
test_ids   = test['TransactionID'].copy()

train = train.drop(columns=['isFraud', 'TransactionID'], errors='ignore')
test  = test.drop(columns=['TransactionID'],              errors='ignore')

print(f'Train : {train.shape}   |   Test : {test.shape}')
print(f'Target distribution — 0: {(y==0).sum()}  |  1 (fraud): {(y==1).sum()}')
print(f'Fraud rate: {y.mean()*100:.2f}%')


# =============================================================================
# 2. PREPROCESSING FOR PCA
#    — Label-encode remaining categoricals
#    — Standard-scale all features  (PCA is sensitive to scale)
# =============================================================================

print('\n── Preprocessing for PCA ──')

# ── Align columns: test must have the same columns as train ──────────────────
missing_in_test  = set(train.columns) - set(test.columns)
missing_in_train = set(test.columns)  - set(train.columns)

for col in missing_in_test:
    test[col]  = 999
for col in missing_in_train:
    train[col] = 999

test = test[train.columns]   # enforce same column order

# ── Label-encode any remaining object columns ────────────────────────────────
cat_cols = train.select_dtypes(include=['object', 'string', 'category']).columns.tolist()
print(f'  Encoding {len(cat_cols)} remaining categorical columns')

for col in cat_cols:
    le = LabelEncoder()
    combined     = pd.concat([train[col].astype(str), test[col].astype(str)])
    le.fit(combined)
    train[col]   = le.transform(train[col].astype(str))
    test[col]    = le.transform(test[col].astype(str))

# ── Replace inf / -inf with NaN then fill ───────────────────────────────────
train.replace([np.inf, -np.inf], np.nan, inplace=True)
test.replace([np.inf, -np.inf],  np.nan, inplace=True)
train.fillna(999, inplace=True)
test.fillna(999,  inplace=True)

# ── Standard scaling (zero mean, unit variance) ──────────────────────────────
scaler     = StandardScaler()
train_sc   = scaler.fit_transform(train)
test_sc    = scaler.transform(test)

print(f'  Scaled train: {train_sc.shape}   |   test: {test_sc.shape}')


# =============================================================================
# 3. PCA — VARIANCE ANALYSIS + OPTIMAL COMPONENT SELECTION
# =============================================================================

print('\n── PCA variance analysis ──')

# Run a full PCA to see the explained variance curve
# (capped at 200 components for speed on large datasets)
N_ANALYSIS = min(200, train_sc.shape[1], train_sc.shape[0])
pca_full   = PCA(n_components=N_ANALYSIS, random_state=42)
pca_full.fit(train_sc)

cumvar = np.cumsum(pca_full.explained_variance_ratio_)

# Find the elbow — fewest components that explain target variance thresholds
targets = [0.80, 0.90, 0.95, 0.99]
for t in targets:
    n = int(np.argmax(cumvar >= t)) + 1
    print(f'  Components for {int(t*100)}% variance: {n}')

# ── Plot explained variance curve ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Cumulative variance
axes[0].plot(range(1, len(cumvar)+1), cumvar * 100, color='#3266ad', linewidth=1.5)
for t in [80, 90, 95]:
    n = int(np.argmax(cumvar >= t/100)) + 1
    axes[0].axhline(t, color='#e24b4a', linestyle='--', linewidth=0.8, alpha=0.7)
    axes[0].annotate(f'{t}% @ {n}', xy=(n, t), xytext=(n+2, t-4),
                     fontsize=8, color='#e24b4a')
axes[0].set_xlabel('Number of components')
axes[0].set_ylabel('Cumulative explained variance (%)')
axes[0].set_title('PCA — cumulative variance')
axes[0].grid(True, alpha=0.3)

# Per-component variance (first 50)
axes[1].bar(range(1, 51),
            pca_full.explained_variance_ratio_[:50] * 100,
            color='#3266ad', alpha=0.8)
axes[1].set_xlabel('Principal component')
axes[1].set_ylabel('Explained variance (%)')
axes[1].set_title('PCA — per-component variance (first 50)')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('pca_variance_curve.png', dpi=120, bbox_inches='tight')
plt.close()
print('  Saved: pca_variance_curve.png')

# ── Select number of components ───────────────────────────────────────────────
# We target 95% explained variance — good balance of compression vs info retention.
# Change this threshold to tune the trade-off.
VARIANCE_TARGET = 0.95
N_COMPONENTS    = int(np.argmax(cumvar >= VARIANCE_TARGET)) + 1
print(f'\n  Selected N_COMPONENTS = {N_COMPONENTS} '
      f'(explains {cumvar[N_COMPONENTS-1]*100:.1f}% variance)')


# =============================================================================
# 4. APPLY PCA TRANSFORM
# =============================================================================

print('\n── Applying PCA ──')

pca      = PCA(n_components=N_COMPONENTS, random_state=42)
train_pca = pca.fit_transform(train_sc)
test_pca  = pca.transform(test_sc)

# Create labelled DataFrames
pca_cols       = [f'PC{i+1}' for i in range(N_COMPONENTS)]
train_pca_df   = pd.DataFrame(train_pca, columns=pca_cols)
test_pca_df    = pd.DataFrame(test_pca,  columns=pca_cols)

print(f'  PCA train: {train_pca_df.shape}')
print(f'  PCA test : {test_pca_df.shape}')

# ── Plot first two principal components coloured by fraud label ───────────────
fig, ax = plt.subplots(figsize=(8, 5))
sample_idx = np.random.choice(len(train_pca_df), size=min(5000, len(train_pca_df)), replace=False)
colors = ['#3266ad' if label == 0 else '#e24b4a' for label in y.iloc[sample_idx]]
ax.scatter(train_pca_df['PC1'].iloc[sample_idx],
           train_pca_df['PC2'].iloc[sample_idx],
           c=colors, alpha=0.3, s=4)
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title('PC1 vs PC2  (blue = legit, red = fraud)')
from matplotlib.lines import Line2D
legend_els = [Line2D([0],[0], marker='o', color='w', markerfacecolor='#3266ad',
                     markersize=8, label='Legit'),
              Line2D([0],[0], marker='o', color='w', markerfacecolor='#e24b4a',
                     markersize=8, label='Fraud')]
ax.legend(handles=legend_els)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig('pca_scatter.png', dpi=120, bbox_inches='tight')
plt.close()
print('  Saved: pca_scatter.png')


# =============================================================================
# 5. CLASS IMBALANCE ANALYSIS
# =============================================================================

print('\n── Class imbalance analysis ──')

counter      = Counter(y)
total        = len(y)
fraud_count  = counter[1]
legit_count  = counter[0]
fraud_pct    = fraud_count / total * 100
imbal_ratio  = legit_count / fraud_count

print(f'  Legitimate transactions : {legit_count:>7,}  ({100-fraud_pct:.2f}%)')
print(f'  Fraud transactions      : {fraud_count:>7,}  ({fraud_pct:.2f}%)')
print(f'  Imbalance ratio         : {imbal_ratio:.1f} : 1')

# ── Class distribution bar chart ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].bar(['Legit (0)', 'Fraud (1)'],
            [legit_count, fraud_count],
            color=['#3266ad', '#e24b4a'], alpha=0.85)
axes[0].set_title('Class distribution — before balancing')
axes[0].set_ylabel('Count')
for i, v in enumerate([legit_count, fraud_count]):
    axes[0].text(i, v + total*0.005, f'{v:,}', ha='center', fontsize=10)
axes[0].grid(True, alpha=0.2, axis='y')

# Pie chart
axes[1].pie([legit_count, fraud_count],
            labels=[f'Legit\n{100-fraud_pct:.1f}%', f'Fraud\n{fraud_pct:.1f}%'],
            colors=['#3266ad', '#e24b4a'],
            autopct='%1.2f%%', startangle=90,
            wedgeprops={'alpha': 0.85})
axes[1].set_title('Class proportion — before balancing')

plt.tight_layout()
plt.savefig('class_imbalance.png', dpi=120, bbox_inches='tight')
plt.close()
print('  Saved: class_imbalance.png')


# =============================================================================
# 6. SMOTE — SYNTHETIC MINORITY OVERSAMPLING
# =============================================================================
# SMOTE creates synthetic fraud samples by interpolating between existing
# fraud samples in feature space.
# IMPORTANT: Applied ONLY on training data (PCA-reduced) — never on test.
# The test set is left untouched to reflect real-world distribution.

print('\n── SMOTE oversampling ──')
print('  Running SMOTE on PCA-reduced training data ...')
print(f'  Before SMOTE — {Counter(y)}')

# ── SMOTE configuration ───────────────────────────────────────────────────────
# sampling_strategy: ratio of minority to majority AFTER resampling.
#   1.0  = full balance (50/50) — may overfit; use for severe imbalance
#   0.5  = fraud becomes 50% the size of legit — gentler
#   0.3  = fraud becomes 30% the size of legit — recommended starting point
# k_neighbors: number of nearest neighbours used for synthesis.
#   Smaller k = more local/conservative synthetic samples
#   Larger  k = more diverse synthetic samples

SAMPLING_STRATEGY = 0.3     # tune this: 0.1 → 1.0
K_NEIGHBORS       = 5       # default; increase to 7-10 for smoother synthesis

smote = SMOTE(
    sampling_strategy=SAMPLING_STRATEGY,
    k_neighbors=K_NEIGHBORS,
    random_state=42,
    n_jobs=-1
)

X_resampled, y_resampled = smote.fit_resample(train_pca_df, y)

counter_after = Counter(y_resampled)
print(f'  After  SMOTE — {counter_after}')
print(f'  New fraud rate: {counter_after[1]/len(y_resampled)*100:.2f}%')
print(f'  Synthetic samples created: {counter_after[1] - fraud_count:,}')
print(f'  Total training samples after SMOTE: {len(X_resampled):,}')

# ── Post-SMOTE distribution plot ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Before vs After bar comparison
labels   = ['Legit (0)', 'Fraud (1)']
before   = [counter[0],       counter[1]]
after    = [counter_after[0], counter_after[1]]
x        = np.arange(len(labels))
width    = 0.35

bars1 = axes[0].bar(x - width/2, before, width, label='Before SMOTE',
                    color=['#3266ad', '#e24b4a'], alpha=0.6)
bars2 = axes[0].bar(x + width/2, after,  width, label='After SMOTE',
                    color=['#3266ad', '#e24b4a'], alpha=1.0)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels)
axes[0].set_title('Class counts — before vs after SMOTE')
axes[0].set_ylabel('Count')
axes[0].legend()
axes[0].grid(True, alpha=0.2, axis='y')

for bar in bars2:
    h = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width()/2, h + len(y_resampled)*0.003,
                 f'{int(h):,}', ha='center', fontsize=8)

# PC1 vs PC2 scatter after SMOTE
real_mask     = np.zeros(len(X_resampled), dtype=bool)
real_mask[:len(train_pca_df)] = True
synth_fraud   = (~real_mask) & (y_resampled == 1)
real_fraud    = real_mask & (y_resampled == 1)
real_legit    = real_mask & (y_resampled == 0)

s_idx = np.random.choice(np.where(real_legit)[0],
                          size=min(3000, real_legit.sum()), replace=False)
axes[1].scatter(X_resampled.iloc[s_idx]['PC1'],
                X_resampled.iloc[s_idx]['PC2'],
                c='#3266ad', alpha=0.2, s=3, label='Legit (real)')
axes[1].scatter(X_resampled[real_fraud]['PC1'],
                X_resampled[real_fraud]['PC2'],
                c='#e24b4a', alpha=0.5, s=5, label='Fraud (real)')
axes[1].scatter(X_resampled[synth_fraud]['PC1'],
                X_resampled[synth_fraud]['PC2'],
                c='#e8a740', alpha=0.5, s=5, label='Fraud (synthetic)')
axes[1].set_title('PC1 vs PC2 — after SMOTE')
axes[1].set_xlabel('PC1')
axes[1].set_ylabel('PC2')
axes[1].legend(markerscale=3, fontsize=8)
axes[1].grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig('smote_result.png', dpi=120, bbox_inches='tight')
plt.close()
print('  Saved: smote_result.png')


# =============================================================================
# 7. SAVE OUTPUTS
# =============================================================================

print('\n── Saving outputs ──')

# ── SMOTE-balanced training data (PCA-reduced) ────────────────────────────────
X_resampled['isFraud'] = y_resampled.values
X_resampled.to_csv('train_pca_smote.csv', index=False)
print('  train_pca_smote.csv  — SMOTE-balanced, PCA-reduced training data')

# ── PCA-reduced test data (no resampling) ────────────────────────────────────
test_pca_df['TransactionID'] = test_ids.values
test_pca_df.to_csv('test_pca.csv', index=False)
print('  test_pca.csv         — PCA-reduced test data (original distribution)')

# ── Save the fitted scaler + PCA objects for inference ───────────────────────
import joblib
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(pca,    'pca.pkl')
print('  scaler.pkl + pca.pkl — fitted objects saved for inference reuse')

# ── Summary ──────────────────────────────────────────────────────────────────
print('\n' + '='*55)
print('PIPELINE SUMMARY')
print('='*55)
print(f'  Original features          : {train.shape[1]}')
print(f'  PCA components kept        : {N_COMPONENTS}  ({VARIANCE_TARGET*100:.0f}% variance)')
print(f'  Compression ratio          : {train.shape[1]/N_COMPONENTS:.1f}x')
print(f'  Train samples before SMOTE : {len(train_pca_df):,}')
print(f'  Train samples after  SMOTE : {len(X_resampled):,}')
print(f'  Synthetic fraud samples    : {counter_after[1] - fraud_count:,}')
print(f'  Final fraud rate           : {counter_after[1]/len(X_resampled)*100:.1f}%')
print(f'  Test samples (unchanged)   : {len(test_pca_df):,}')
print('='*55)
print('\nOutput files:')
print('  train_pca_smote.csv  → use as X_train / y_train for modelling')
print('  test_pca.csv         → use as X_test for inference')
print('  pca_variance_curve.png')
print('  pca_scatter.png')
print('  class_imbalance.png')
print('  smote_result.png')