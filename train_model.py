import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ─────────────────────────────────────────────
# PATH SETUP
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(BASE_DIR, "drugs_dataset.csv")

if not os.path.exists(data_path):
    print(f"❌ ERROR: Cannot find '{data_path}'.")
    print("Make sure 'drugs_dataset.csv' is in the same folder as this script!")
else:

    # ─────────────────────────────────────────────
    # 1. LOAD DATA
    # ─────────────────────────────────────────────
    data = pd.read_csv(data_path)

    print("=" * 50)
    print("📊 DATA OVERVIEW")
    print("=" * 50)
    print(f"Shape       : {data.shape}")
    print(f"Null Values :\n{data.isnull().sum()}")
    print(f"\nFirst 5 Rows:")
    print(data.head())
    print("=" * 50)

    # ─────────────────────────────────────────────
    # 2. CLEAN & AUGMENT
    # ─────────────────────────────────────────────
    aggregates = ['Total State (S)', 'Total UT(S)', 'Total (All India)']
    data = data[~data['State/UT'].isin(aggregates)].copy()

    numeric_data = (
        data.drop(columns=['Sl. No.', 'State/UT'], errors='ignore')
        .apply(pd.to_numeric, errors='coerce')
        .fillna(0)
    )
    state_names = data['State/UT'].values
    synthetic_list = []

    for i in range(len(data)):
        original_vals = numeric_data.iloc[i].values
        for _ in range(15):
            noise = np.random.uniform(0.8, 1.2, size=len(original_vals))
            new_row = dict(zip(numeric_data.columns, original_vals * noise))
            new_row['State/UT'] = state_names[i]
            synthetic_list.append(new_row)

    df_aug = pd.DataFrame(synthetic_list)
    df_aug["total_drugs"] = df_aug.drop(columns=['State/UT']).sum(axis=1)

    # ─────────────────────────────────────────────
    # 3. LABELING
    # ─────────────────────────────────────────────
    mean_val = df_aug["total_drugs"].mean()
    std_val  = df_aug["total_drugs"].std()

    def risk_label(x):
        jitter = np.random.normal(0, std_val * 0.1)
        val = x + jitter
        if val < (mean_val - 0.8 * std_val):
            return 0  # Low Risk
        elif val < (mean_val + 0.8 * std_val):
            return 1  # Medium Risk
        else:
            return 2  # High Risk

    df_aug["risk_level"] = df_aug["total_drugs"].apply(risk_label)

    # ✅ Class distribution check
    print("\n📊 Class Distribution:")
    counts = df_aug["risk_level"].value_counts().sort_index()
    print(f"  Low    (0): {counts.get(0, 0)}")
    print(f"  Medium (1): {counts.get(1, 0)}")
    print(f"  High   (2): {counts.get(2, 0)}")

    # ✅ Warn if any class is missing
    missing = [i for i in [0, 1, 2] if counts.get(i, 0) == 0]
    if missing:
        print(f"⚠️  WARNING: Classes {missing} have 0 samples! Check labeling thresholds.")
    print("=" * 50)

    # ─────────────────────────────────────────────
    # 4. TRAIN / TEST SPLIT
    # ─────────────────────────────────────────────
    X = df_aug.drop(columns=["risk_level", "total_drugs", "State/UT"])
    y = df_aug["risk_level"]

    # ✅ stratify only works if all classes have samples
    unique_classes = y.nunique()
    stratify_arg = y if unique_classes == 3 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )
    print(f"\n🔀 Train size : {X_train.shape[0]} samples")
    print(f"🔀 Test size  : {X_test.shape[0]} samples")

    # ─────────────────────────────────────────────
    # 5. MODEL TRAINING
    # ─────────────────────────────────────────────
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=4,
        random_state=42,
        class_weight='balanced'
    )
    model.fit(X_train, y_train)
    print("\n✅ Model trained successfully!")

    # ─────────────────────────────────────────────
    # 6. EVALUATION
    # ─────────────────────────────────────────────
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("\n📈 Model Evaluation:")
    print(f"🎯 Accuracy : {acc * 100:.2f}%")
    print("\nClassification Report:")

    # ✅ Fixed: labels=[0,1,2] forces all 3 classes to show even if one is missing in predictions
    present_classes  = sorted(y_test.unique())
    all_labels       = [0, 1, 2]
    all_target_names = ["Low", "Medium", "High"]
    present_names    = [all_target_names[i] for i in present_classes]

    print(classification_report(
        y_test, y_pred,
        labels=present_classes,         # ✅ only include classes actually in y_test
        target_names=present_names,     # ✅ matched to present classes
        zero_division=0
    ))

    # ─────────────────────────────────────────────
    # 7. SAVE MODEL & METADATA
    # ─────────────────────────────────────────────
    model_path   = os.path.join(BASE_DIR, "drug_model.pkl")
    meta_path    = os.path.join(BASE_DIR, "model_meta.pkl")
    columns_path = os.path.join(BASE_DIR, "feature_columns.pkl")

    joblib.dump(model, model_path)
    joblib.dump({'mean': mean_val, 'std': std_val, 'acc': acc}, meta_path)
    joblib.dump(list(X.columns), columns_path)

    print("\n" + "=" * 50)
    print(f"✅ SUCCESS! Files saved in: {BASE_DIR}")
    print(f"   → drug_model.pkl")
    print(f"   → model_meta.pkl")
    print(f"   → feature_columns.pkl")
    print("=" * 50)
