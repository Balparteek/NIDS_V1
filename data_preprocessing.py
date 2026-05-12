"""
Data Preprocessing Pipeline for Network Intrusion Detection
Handles extreme class imbalance (BENIGN: 2.27M vs Heartbleed: 11)

Requirements:
    pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV dataset. Adjust sep/encoding as needed."""
    print("=" * 60)
    print("STEP 1: Loading Data")
    print("=" * 60)

    df = pd.read_csv(filepath, low_memory=False)

    # Strip whitespace from column names (common in CIC datasets)
    df.columns = df.columns.str.strip()

    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS
# ─────────────────────────────────────────────

def eda(df: pd.DataFrame, label_col: str = 'Label') -> None:
    """Print key EDA statistics and plot class distribution."""
    print("\n" + "=" * 60)
    print("STEP 2: Exploratory Data Analysis")
    print("=" * 60)

    # Class distribution
    print("\nClass Distribution:")
    dist = df[label_col].value_counts()
    print(dist.to_string())
    print(f"\nImbalance ratio (max/min): {dist.max() / dist.min():.0f}:1")

    # Missing values
    null_counts = df.isnull().sum()
    print(f"\nColumns with nulls: {(null_counts > 0).sum()}")
    if null_counts.any():
        print(null_counts[null_counts > 0])

    # Infinite values (common in CIC-IDS datasets)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    inf_counts = np.isinf(df[numeric_cols]).sum()
    print(f"\nColumns with Inf values: {(inf_counts > 0).sum()}")
    if inf_counts.any():
        print(inf_counts[inf_counts > 0])

    # Data types
    print(f"\nData types:\n{df.dtypes.value_counts().to_string()}")

    # Plot class distribution
    plt.figure(figsize=(14, 5))
    ax = dist.plot(kind='bar', color='steelblue', edgecolor='white')
    ax.set_yscale('log')
    ax.set_title('Class Distribution (log scale)', fontsize=14)
    ax.set_xlabel('Label')
    ax.set_ylabel('Count (log)')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('class_distribution.png', dpi=150)
    plt.close()
    print("\nSaved: class_distribution.png")


# ─────────────────────────────────────────────
# 3. CLEANING
# ─────────────────────────────────────────────

def clean_data(df: pd.DataFrame, label_col: str = 'Label') -> pd.DataFrame:
    """Remove duplicates, fix infinities, handle nulls."""
    print("\n" + "=" * 60)
    print("STEP 3: Cleaning")
    print("=" * 60)

    original_shape = df.shape

    # Drop duplicate rows
    df = df.drop_duplicates()
    print(f"Dropped duplicates: {original_shape[0] - len(df)} rows removed")

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # Replace ±Inf with NaN, then fill with column median
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    inf_filled = df[numeric_cols].isnull().sum().sum()
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    print(f"Replaced Inf/NaN values: {inf_filled} cells fixed")

    # Drop columns with zero variance (carry no information)
    zero_var_cols = [c for c in numeric_cols if df[c].std() == 0]
    if zero_var_cols:
        df = df.drop(columns=zero_var_cols)
        print(f"Dropped zero-variance columns: {zero_var_cols}")

    print(f"Clean shape: {df.shape}")
    return df


# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING & ENCODING
# ─────────────────────────────────────────────

def encode_and_select(
    df: pd.DataFrame,
    label_col: str = 'Label',
    drop_cols: list = None
) -> tuple[pd.DataFrame, pd.Series, LabelEncoder]:
    """Encode labels, drop irrelevant columns, return X and y."""
    print("\n" + "=" * 60)
    print("STEP 4: Encoding & Feature Selection")
    print("=" * 60)

    # Columns to drop (timestamps, IPs, ports — adjust to your dataset)
    default_drop = ['Flow ID', 'Source IP', 'Destination IP',
                    'Timestamp', 'src_ip', 'dst_ip']
    drop_cols = drop_cols or []
    to_drop = [c for c in default_drop + drop_cols if c in df.columns]
    if to_drop:
        df = df.drop(columns=to_drop)
        print(f"Dropped identifier columns: {to_drop}")

    # Encode target label
    le = LabelEncoder()
    y = le.fit_transform(df[label_col])
    X = df.drop(columns=[label_col])

    # Encode any remaining categorical columns
    cat_cols = X.select_dtypes(include=['object', 'category']).columns
    for col in cat_cols:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        print(f"Encoded categorical column: {col}")

    print(f"\nClasses ({len(le.classes_)}):")
    for i, cls in enumerate(le.classes_):
        print(f"  {i:2d} → {cls}")

    print(f"\nFeature matrix: {X.shape}")
    return X, pd.Series(y), le


# ─────────────────────────────────────────────
# 5. TRAIN / TEST SPLIT (STRATIFIED)
# ─────────────────────────────────────────────

def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> tuple:
    """Stratified split to preserve class ratios in both sets."""
    print("\n" + "=" * 60)
    print("STEP 5: Stratified Train/Test Split")
    print("=" * 60)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state
    )
    print(f"Train size : {X_train.shape[0]:,}")
    print(f"Test size  : {X_test.shape[0]:,}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# 6. SCALING
# ─────────────────────────────────────────────

def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str = 'standard'
) -> tuple[np.ndarray, np.ndarray, object]:
    """
    Fit scaler on training set only, transform both sets.
    method: 'standard' (zero mean, unit var) or 'minmax' (0–1)
    """
    print("\n" + "=" * 60)
    print(f"STEP 6: Feature Scaling ({method})")
    print("=" * 60)

    scaler = StandardScaler() if method == 'standard' else MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print(f"Scaler fit on training set only (no data leakage).")
    print(f"Train — mean: {X_train_scaled.mean():.4f}, std: {X_train_scaled.std():.4f}")
    return X_train_scaled, X_test_scaled, scaler


# ─────────────────────────────────────────────
# 7. HANDLE CLASS IMBALANCE
# ─────────────────────────────────────────────

def handle_imbalance(
    X_train: np.ndarray,
    y_train: pd.Series,
    strategy: str = 'combined',
    random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """
    Resample the TRAINING set only.

    strategy options:
      'smote'    — oversample minority classes with SMOTE
      'under'    — undersample BENIGN (majority) class
      'combined' — SMOTE minorities + undersample majority (recommended)
      'weights'  — no resampling; return class weights for model instead
    """
    print("\n" + "=" * 60)
    print(f"STEP 7: Handling Class Imbalance (strategy='{strategy}')")
    print("=" * 60)

    print(f"Before resampling — shape: {X_train.shape}, classes: {np.unique(y_train, return_counts=True)}")

    if strategy == 'smote':
        # Oversample all minority classes to at least k_neighbors threshold
        smote = SMOTE(
            sampling_strategy='not majority',
            k_neighbors=5,
            random_state=random_state
        )
        X_res, y_res = smote.fit_resample(X_train, y_train)

    elif strategy == 'under':
        # Undersample only the majority class (BENIGN)
        counts = pd.Series(y_train).value_counts()
        majority_class = counts.idxmax()
        # Keep majority at 3× the second most common class
        target_majority = int(counts.iloc[1] * 3)
        sampling = {majority_class: target_majority}
        rus = RandomUnderSampler(sampling_strategy=sampling, random_state=random_state)
        X_res, y_res = rus.fit_resample(X_train, y_train)

    elif strategy == 'combined':
        # Step 1 — undersample BENIGN aggressively
        counts = pd.Series(y_train).value_counts()
        majority_class = counts.idxmax()
        target_majority = min(300_000, counts.iloc[0])  # cap at 300k
        under_sampling = {majority_class: target_majority}

        rus = RandomUnderSampler(sampling_strategy=under_sampling, random_state=random_state)
        X_under, y_under = rus.fit_resample(X_train, y_train)

        # Step 2 — SMOTE on minority classes (need ≥ k_neighbors+1 samples)
        # Classes with < 6 samples can't use SMOTE; handle separately
        after_under_counts = pd.Series(y_under).value_counts()
        smote_target = {}
        for cls, cnt in after_under_counts.items():
            if cnt < 6:
                # Duplicate to 10 so SMOTE can run (k_neighbors=5 needs ≥6)
                smote_target[cls] = 10
            elif cnt < 1000:
                smote_target[cls] = 1000

        if smote_target:
            smote = SMOTE(
                sampling_strategy=smote_target,
                k_neighbors=5,
                random_state=random_state
            )
            X_res, y_res = smote.fit_resample(X_under, y_under)
        else:
            X_res, y_res = X_under, y_under

    elif strategy == 'weights':
        # No resampling — return weights dict instead
        classes = np.unique(y_train)
        weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weights = dict(zip(classes, weights))
        print("Class weights (pass to model as class_weight=):")
        for cls, w in class_weights.items():
            print(f"  Class {cls}: {w:.4f}")
        return X_train, np.array(y_train)  # unchanged data

    else:
        raise ValueError(f"Unknown strategy: '{strategy}'. Use smote/under/combined/weights.")

    print(f"\nAfter resampling — shape: {X_res.shape}")
    resampled_counts = pd.Series(y_res).value_counts()
    print(resampled_counts.to_string())
    return X_res, y_res


# ─────────────────────────────────────────────
# 8. COMPUTE CLASS WEIGHTS (for model training)
# ─────────────────────────────────────────────

def get_class_weights(y_train: np.ndarray) -> dict:
    """Return class_weight dict for use in sklearn/XGBoost models."""
    classes = np.unique(y_train)
    weights = compute_class_weight('balanced', classes=classes, y=y_train)
    return dict(zip(classes, weights))


# ─────────────────────────────────────────────
# 9. SAVE PROCESSED DATA
# ─────────────────────────────────────────────

def save_processed(
    X_train, X_test,
    y_train, y_test,
    le: LabelEncoder,
    scaler,
    output_dir: str = '.',
    model=None,
) -> None:
    """
    Save all artifacts needed for inference:
      - scaler.pkl        — fitted StandardScaler / MinMaxScaler
      - label_encoder.pkl — fitted LabelEncoder (int → class name)
      - model.pkl         — trained classifier (if provided)
      - X/y .npy arrays   — for offline evaluation / debugging
    """
    import os, joblib
    os.makedirs(output_dir, exist_ok=True)

    np.save(f'{output_dir}/X_train.npy', X_train)
    np.save(f'{output_dir}/X_test.npy',  X_test)
    np.save(f'{output_dir}/y_train.npy', y_train)
    np.save(f'{output_dir}/y_test.npy',  y_test)

    joblib.dump(scaler, f'{output_dir}/scaler.pkl')
    print(f"  Saved: {output_dir}/scaler.pkl")

    joblib.dump(le, f'{output_dir}/label_encoder.pkl')
    print(f"  Saved: {output_dir}/label_encoder.pkl")

    if model is not None:
        joblib.dump(model, f'{output_dir}/model.pkl')
        print(f"  Saved: {output_dir}/model.pkl")
    else:
        print("  [!] No model passed — model.pkl NOT saved. Call save_processed(model=clf) after training.")

    print(f"\nAll artifacts written to '{output_dir}/'")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def run_pipeline(
    filepath: str,
    label_col: str = 'Label',
    imbalance_strategy: str = 'combined',
    scaling_method: str = 'standard',
    test_size: float = 0.2,
    output_dir: str = 'processed',
    random_state: int = 42
):
    """
    Run the complete preprocessing pipeline end-to-end.

    Args:
        filepath          : Path to raw CSV file
        label_col         : Name of the target column
        imbalance_strategy: 'combined' | 'smote' | 'under' | 'weights'
        scaling_method    : 'standard' | 'minmax'
        test_size         : Fraction for test set (default 0.2)
        output_dir        : Directory to save processed files
        random_state      : Seed for reproducibility

    Returns:
        dict with X_train, X_test, y_train, y_test, le, scaler, class_weights
    """
    # 1. Load
    df = load_data(filepath)

    # 2. EDA
    eda(df, label_col)

    # 3. Clean
    df = clean_data(df, label_col)

    # 4. Encode
    X, y, le = encode_and_select(df, label_col)

    # 5. Split (before resampling to avoid leakage)
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=test_size, random_state=random_state
    )

    # 6. Scale
    X_train_sc, X_test_sc, scaler = scale_features(
        X_train, X_test, method=scaling_method
    )

    # 7. Resample (training set only)
    X_train_res, y_train_res = handle_imbalance(
        X_train_sc, y_train,
        strategy=imbalance_strategy,
        random_state=random_state
    )

    # 8. Class weights (useful even after resampling, for model fine-tuning)
    class_weights = get_class_weights(y_train_res)
    print(f"\nClass weights for model: {class_weights}")

    # 9. Save preprocessing artifacts (model saved separately below after training)
    save_processed(X_train_res, X_test_sc, y_train_res, y_test, le, scaler, output_dir)

    print("\n" + "=" * 60)
    print("Pipeline complete!")
    print(f"  X_train (resampled) : {X_train_res.shape}")
    print(f"  X_test (original)   : {X_test_sc.shape}")
    print("  Next: train your model, then save it with joblib.dump(clf, output_dir+'/model.pkl')")
    print("=" * 60)

    return {
        'X_train': X_train_res,
        'X_test':  X_test_sc,
        'y_train': y_train_res,
        'y_test':  y_test.values,
        'label_encoder': le,
        'scaler': scaler,
        'class_weights': class_weights,
        'output_dir': output_dir,
    }


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == '__main__':
    # ── Update this path to your dataset ──
    DATASET_PATH = 'cicids2017.csv'  # or pass via argparse

    results = run_pipeline(
        filepath=DATASET_PATH,
        label_col='Label',
        imbalance_strategy='combined',  # recommended for your distribution
        scaling_method='standard',
        test_size=0.2,
        output_dir='processed',
        random_state=42
    )

    # ── Train model ──────────────────────────────────────────────
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import classification_report

    print("\nTraining RandomForest (100 trees)...")
    clf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    )
    clf.fit(results['X_train'], results['y_train'])

    # ── Evaluate ─────────────────────────────────────────────────
    y_pred = clf.predict(results['X_test'])
    le     = results['label_encoder']

    print("\nClassification Report:")
    print(classification_report(
        results['y_test'], y_pred,
        target_names=le.classes_,
        zero_division=0
    ))

    # ── Save model alongside scaler + label_encoder ───────────────
    # scaler.pkl and label_encoder.pkl were already saved by run_pipeline().
    # We save model.pkl here so all three artifacts live in the same folder
    # and capture_and_predict.py can load them without any manual steps.
    output_dir = results['output_dir']
    joblib.dump(clf, f'{output_dir}/model.pkl')
    print(f"\nSaved: {output_dir}/model.pkl")
    print(f"Saved: {output_dir}/scaler.pkl")
    print(f"Saved: {output_dir}/label_encoder.pkl")
    print("\nAll three artifacts are ready. Run capture_and_predict.py to start live detection.")
