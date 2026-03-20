# =============================================================================
# IEEE-CIS Fraud Detection — Feature Engineering
#
# Sections:
#   1. Load preprocessed data
#   2. TransactionDT engineering  (time-based features)
#   3. TransactionAmt engineering (amount-based features)
#   4. V-column engineering       (anonymized Vesta features)
#   5. Identity feature engineering
#   6. Aggregation / frequency encoding features
#   7. Save final feature-engineered datasets
# =============================================================================

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


# =============================================================================
# 1. LOAD DATA
# =============================================================================
# Using Plan B output (999-filled) as base — switch to planA if preferred.
# All four files were merged and saved in the preprocessing step.

train = pd.read_csv('train_planA.csv') # given plan train_planB.csv
test  = pd.read_csv('test_planA.csv') # given plan test_planB.csv

# Separate target
y_train = train['isFraud'].copy()
train   = train.drop(columns=['isFraud'])

print('Loaded train:', train.shape)
print('Loaded test :', test.shape)

# Combined pool — many features are engineered on train+test together so that
# frequency/aggregation stats are not biased toward train distribution.
# We tag each row to split back later.
train['_is_train'] = 1
test['_is_train']  = 0
df = pd.concat([train, test], axis=0, ignore_index=True)
print('Combined pool:', df.shape)


# =============================================================================
# 2. TransactionDT ENGINEERING
# =============================================================================
# TransactionDT is seconds elapsed from a reference point (not a real timestamp).
# We recover interpretable time signals from it.

print('\n── TransactionDT engineering ──')

if 'TransactionDT' in df.columns:

    # Reference start date used in most Kaggle kernels for this competition
    START_DATE = pd.Timestamp('2017-12-01')

    df['DT'] = START_DATE + pd.to_timedelta(df['TransactionDT'], unit='s')

    # ── Calendar features ─────────────────────────────────────────────────
    df['DT_day_of_week']  = df['DT'].dt.dayofweek          # 0=Mon … 6=Sun
    df['DT_hour']         = df['DT'].dt.hour                # 0–23
    df['DT_day']          = df['DT'].dt.day                 # 1–31
    df['DT_month']        = df['DT'].dt.month               # 1–12
    df['DT_week_of_year'] = df['DT'].dt.isocalendar().week.astype(int)

    # ── Derived cycle features ─────────────────────────────────────────────
    # Encode cyclical features as sin/cos so Monday and Sunday are "close"
    df['DT_hour_sin']        = np.sin(2 * np.pi * df['DT_hour']        / 24)
    df['DT_hour_cos']        = np.cos(2 * np.pi * df['DT_hour']        / 24)
    df['DT_day_of_week_sin'] = np.sin(2 * np.pi * df['DT_day_of_week'] / 7)
    df['DT_day_of_week_cos'] = np.cos(2 * np.pi * df['DT_day_of_week'] / 7)

    # ── Business logic flags ───────────────────────────────────────────────
    df['DT_is_weekend']     = (df['DT_day_of_week'] >= 5).astype(int)
    df['DT_is_night']       = ((df['DT_hour'] >= 22) | (df['DT_hour'] <= 5)).astype(int)
    df['DT_is_business_hr'] = ((df['DT_hour'] >= 9) & (df['DT_hour'] <= 17)).astype(int)

    # ── Transaction velocity: seconds since last transaction (same day) ────
    # Useful signal: fraudsters often transact in bursts
    df = df.sort_values('TransactionDT')
    df['DT_seconds_from_midnight'] = (df['DT_hour'] * 3600
                                      + df['DT'].dt.minute * 60
                                      + df['DT'].dt.second)

    # Drop the helper datetime column (not needed for modelling)
    df = df.drop(columns=['DT'])

    dt_feats = [c for c in df.columns if c.startswith('DT_')]
    print(f'  Created {len(dt_feats)} TransactionDT features: {dt_feats}')
else:
    print('  TransactionDT column not found — skipping.')


# =============================================================================
# 3. TransactionAmt ENGINEERING
# =============================================================================
print('\n── TransactionAmt engineering ──')

if 'TransactionAmt' in df.columns:

    # ── Log transform — amount is right-skewed ─────────────────────────────
    df['Amt_log1p'] = np.log1p(df['TransactionAmt'])

    # ── Decimal / cents component ──────────────────────────────────────────
    # Fraudsters often use round numbers or specific cent patterns
    df['Amt_decimal']      = (df['TransactionAmt'] - np.floor(df['TransactionAmt'])).round(3)
    df['Amt_is_round']     = (df['Amt_decimal'] == 0).astype(int)
    df['Amt_decimal_bin']  = pd.cut(df['Amt_decimal'],
                                    bins=[0, 0.01, 0.25, 0.50, 0.75, 0.99, 1.0],
                                    labels=[0, 1, 2, 3, 4, 5]).astype(float)

    # ── Amount bucketing ───────────────────────────────────────────────────
    df['Amt_bin'] = pd.cut(df['TransactionAmt'],
                           bins=[0, 10, 50, 100, 500, 1000, 5000, np.inf],
                           labels=[0, 1, 2, 3, 4, 5, 6]).astype(float)

    # ── Aggregated amount statistics per card / email / device ────────────
    # We compute mean, std, and ratio-to-mean for each grouping key
    for grp_col in ['card1', 'card4', 'card6', 'P_emaildomain']:
        if grp_col not in df.columns:
            continue
        grp_mean = df.groupby(grp_col)['TransactionAmt'].transform('mean')
        grp_std  = df.groupby(grp_col)['TransactionAmt'].transform('std').fillna(0)
        suffix   = grp_col.replace('_', '')
        df[f'Amt_mean_{suffix}']  = grp_mean
        df[f'Amt_std_{suffix}']   = grp_std
        df[f'Amt_ratio_{suffix}'] = df['TransactionAmt'] / (grp_mean + 1e-9)

    amt_feats = [c for c in df.columns if c.startswith('Amt_')]
    print(f'  Created {len(amt_feats)} TransactionAmt features: {amt_feats}')
else:
    print('  TransactionAmt column not found — skipping.')


# =============================================================================
# 4. V-COLUMN ENGINEERING
# =============================================================================
# The 339 V-columns (V1–V339) were engineered by Vesta (the company).
# They are anonymized but grouped by internal logic.
# Strategy:
#   a) Identify null-pattern groups — columns with identical null masks
#      are likely from the same underlying feature set.
#   b) Compute within-group statistics (sum, mean, std, nunique, null_count)
#      as higher-level features.
#   c) PCA-reduce dense V-subgroups to capture trend directions.

print('\n── V-column engineering ──')

v_cols = [c for c in df.columns if c.startswith('V') and c[1:].isdigit()]
print(f'  Found {len(v_cols)} V-columns')

if len(v_cols) > 0:

    # ── 4a. Group columns by their null-mask signature ─────────────────────
    # Two columns sharing the same null pattern likely belong to the same
    # Vesta sub-feature group.
    null_masks = {}
    for col in v_cols:
        # Use a compact hash of the null-boolean array as the group key
        mask_key = tuple(df[col].isnull().values[::50])   # sample every 50 rows for speed
        null_masks.setdefault(mask_key, []).append(col)

    v_groups = [cols for cols in null_masks.values() if len(cols) > 1]
    print(f'  Identified {len(v_groups)} null-pattern groups '
          f'(sizes: {sorted([len(g) for g in v_groups], reverse=True)[:10]} ...)')

    # ── 4b. Within-group aggregate features ────────────────────────────────
    for idx, grp in enumerate(v_groups):
        grp_df = df[grp].replace(999, np.nan)          # treat 999-filled as NaN for stats
        prefix = f'Vgrp{idx}'

        df[f'{prefix}_sum']        = grp_df.sum(axis=1)
        df[f'{prefix}_mean']       = grp_df.mean(axis=1)
        df[f'{prefix}_std']        = grp_df.std(axis=1).fillna(0)
        df[f'{prefix}_min']        = grp_df.min(axis=1)
        df[f'{prefix}_max']        = grp_df.max(axis=1)
        df[f'{prefix}_range']      = df[f'{prefix}_max'] - df[f'{prefix}_min']
        df[f'{prefix}_null_count'] = grp_df.isnull().sum(axis=1)
        df[f'{prefix}_nunique']    = grp_df.nunique(axis=1)

    vgrp_feats = [c for c in df.columns if c.startswith('Vgrp')]
    print(f'  Created {len(vgrp_feats)} V-group aggregate features')

    # ── 4c. PCA on each V-group (captures the main trend direction) ─────────
    # Only applied to groups with >=5 columns to make PCA meaningful.
    try:
        from sklearn.preprocessing import StandardScaler
        from sklearn.decomposition import PCA

        pca_feats_created = 0
        for idx, grp in enumerate(v_groups):
            if len(grp) < 5:
                continue
            grp_data = df[grp].replace(999, np.nan).fillna(0).values
            scaler   = StandardScaler()
            grp_scaled = scaler.fit_transform(grp_data)

            n_components = min(3, len(grp))    # keep top 3 principal components
            pca    = PCA(n_components=n_components, random_state=42)
            pca_result = pca.fit_transform(grp_scaled)

            for k in range(n_components):
                df[f'Vgrp{idx}_pca{k+1}'] = pca_result[:, k]
                pca_feats_created += 1

            expl = pca.explained_variance_ratio_.cumsum()[-1]
            print(f'    Vgrp{idx} ({len(grp)} cols): PCA top-{n_components} '
                  f'explains {expl*100:.1f}% variance')

        print(f'  Created {pca_feats_created} PCA features across V-groups')

    except ImportError:
        print('  sklearn not found — skipping PCA step')

    # ── 4d. V-column trend features ────────────────────────────────────────
    # For sequentially numbered V-groups (e.g. V1–V11), the delta between
    # consecutive columns can capture "change" patterns.
    # We create diff features for the first few tight sequences.
    sequences = [
        list(range(1,  12)),    # V1–V11
        list(range(12, 35)),    # V12–V34
        list(range(35, 53)),    # V35–V52
        list(range(53, 75)),    # V53–V74
    ]
    diff_feats = 0
    for seq in sequences:
        seq_cols = [f'V{i}' for i in seq if f'V{i}' in df.columns]
        if len(seq_cols) < 2:
            continue
        for i in range(1, len(seq_cols)):
            col_a = seq_cols[i-1]
            col_b = seq_cols[i]
            df[f'{col_a}_minus_{col_b}'] = df[col_a] - df[col_b]
            diff_feats += 1
    print(f'  Created {diff_feats} V-column consecutive diff features')

else:
    print('  No V-columns found — skipping V-column engineering.')


# =============================================================================
# 5. IDENTITY FEATURE ENGINEERING
# =============================================================================
print('\n── Identity feature engineering ──')

# ── DeviceInfo — extract OS / browser family ──────────────────────────────
if 'DeviceInfo' in df.columns:
    # DeviceInfo contains strings like "Windows", "iOS Device",
    # "SAMSUNG SM-G892A Build/NRD90M", etc.
    dev = df['DeviceInfo'].astype(str).str.lower()

    df['Dev_is_windows'] = dev.str.contains('windows').astype(int)
    df['Dev_is_ios']     = dev.str.contains('ios|iphone|ipad').astype(int)
    df['Dev_is_android'] = dev.str.contains('android|samsung|huawei|xiaomi|lg').astype(int)
    df['Dev_is_mac']     = dev.str.contains('mac').astype(int)
    df['Dev_is_trident'] = dev.str.contains('trident').astype(int)   # old IE

    print('  Created 5 DeviceInfo binary flags')

# ── id_30 (OS string) — extract OS family & major version ─────────────────
if 'id_30' in df.columns:
    os_str = df['id_30'].astype(str).str.lower()

    df['OS_is_windows'] = os_str.str.contains('windows').astype(int)
    df['OS_is_ios']     = os_str.str.contains('ios').astype(int)
    df['OS_is_android'] = os_str.str.contains('android').astype(int)
    df['OS_is_mac']     = os_str.str.contains('mac os').astype(int)

    # Extract major OS version number
    df['OS_version'] = os_str.str.extract(r'(\d+)').fillna(-1).astype(float)
    print('  Created 5 id_30 (OS) features')

# ── id_31 (browser string) — extract browser family ───────────────────────
if 'id_31' in df.columns:
    br = df['id_31'].astype(str).str.lower()

    df['BR_is_chrome']  = br.str.contains('chrome').astype(int)
    df['BR_is_safari']  = br.str.contains('safari').astype(int)
    df['BR_is_firefox'] = br.str.contains('firefox').astype(int)
    df['BR_is_ie']      = br.str.contains('ie|trident').astype(int)
    df['BR_is_edge']    = br.str.contains('edge').astype(int)
    df['BR_is_mobile']  = br.str.contains('mobile|android').astype(int)

    # Browser version number
    df['BR_version'] = br.str.extract(r'(\d+\.\d+)').fillna(-1).astype(float)
    print('  Created 7 id_31 (browser) features')

# ── id_33 (screen resolution) — extract width & height ────────────────────
if 'id_33' in df.columns:
    res = df['id_33'].astype(str)
    df['Screen_width']  = res.str.extract(r'^(\d+)x').fillna(-1).astype(float)
    df['Screen_height'] = res.str.extract(r'x(\d+)$').fillna(-1).astype(float)
    df['Screen_pixels'] = df['Screen_width'] * df['Screen_height']
    df['Screen_ratio']  = (df['Screen_width'] / (df['Screen_height'] + 1e-9)).round(3)
    print('  Created 4 id_33 (screen resolution) features')


# =============================================================================
# 6. AGGREGATION / FREQUENCY ENCODING FEATURES
# =============================================================================
# Count-encoding: how often does each card/email/device value appear?
# Rare values are associated with fraud more often.

print('\n── Aggregation & frequency encoding ──')

freq_cols = ['card1', 'card2', 'card3', 'card4', 'card5', 'card6',
             'P_emaildomain', 'R_emaildomain', 'DeviceType', 'DeviceInfo',
             'addr1', 'addr2']

freq_cols = [c for c in freq_cols if c in df.columns]

for col in freq_cols:
    freq_map = df[col].value_counts(dropna=False)
    df[f'{col}_freq'] = df[col].map(freq_map).fillna(0).astype(int)

print(f'  Created {len(freq_cols)} frequency-encoded columns: {freq_cols}')

# ── Cross-column aggregations (card1 × addr1, card1 × P_emaildomain) ───────
cross_pairs = [
    ('card1', 'addr1'),
    ('card1', 'P_emaildomain'),
    ('card1', 'card5'),
    ('card2', 'addr2'),
]
cross_feats = 0
for col_a, col_b in cross_pairs:
    if col_a not in df.columns or col_b not in df.columns:
        continue
    combo_key = df[col_a].astype(str) + '_' + df[col_b].astype(str)
    freq_map  = combo_key.value_counts()
    df[f'{col_a}_{col_b}_freq'] = combo_key.map(freq_map).fillna(0).astype(int)
    cross_feats += 1

print(f'  Created {cross_feats} cross-column frequency features')

# ── TransactionAmt × card statistics ──────────────────────────────────────
if 'TransactionAmt' in df.columns and 'card1' in df.columns:
    df['card1_Amt_mean']  = df.groupby('card1')['TransactionAmt'].transform('mean')
    df['card1_Amt_std']   = df.groupby('card1')['TransactionAmt'].transform('std').fillna(0)
    df['card1_Amt_ratio'] = df['TransactionAmt'] / (df['card1_Amt_mean'] + 1e-9)
    print('  Created 3 card1 × TransactionAmt aggregation features')


# =============================================================================
# 7. CLEAN UP & SAVE
# =============================================================================

print('\n── Finalising ──')

# Split back into train and test
train_fe = df[df['_is_train'] == 1].drop(columns=['_is_train']).reset_index(drop=True)
test_fe  = df[df['_is_train'] == 0].drop(columns=['_is_train']).reset_index(drop=True)

# Re-attach target
train_fe['isFraud'] = y_train.values

# Fill any remaining NaN introduced during feature engineering
train_fe = train_fe.fillna(999)
test_fe  = test_fe.fillna(999)

print('Final train shape:', train_fe.shape)
print('Final test  shape:', test_fe.shape)

new_feats = train_fe.shape[1] - train.shape[1]
print(f'New features created: ~{new_feats}')

train_fe.to_csv('train_features.csv', index=False)
test_fe.to_csv('test_features.csv',   index=False)
print('\nSaved: train_features.csv  |  test_features.csv')

# ── Feature summary ────────────────────────────────────────────────────────
categories = {
    'TransactionDT':  [c for c in train_fe.columns if c.startswith('DT_')],
    'TransactionAmt': [c for c in train_fe.columns if c.startswith('Amt_')],
    'V-group stats':  [c for c in train_fe.columns if c.startswith('Vgrp') and not 'pca' in c],
    'V-group PCA':    [c for c in train_fe.columns if 'pca' in c],
    'V-col diffs':    [c for c in train_fe.columns if '_minus_' in c],
    'Device/Browser': [c for c in train_fe.columns if c.startswith(('Dev_','OS_','BR_','Screen_'))],
    'Frequency enc.': [c for c in train_fe.columns if c.endswith('_freq')],
}

print('\n── Feature engineering summary ──')
for cat, cols in categories.items():
    print(f'  {cat:<22} {len(cols):>4} features')
print(f'  {"TOTAL NEW":.<22} {sum(len(v) for v in categories.values()):>4} features')