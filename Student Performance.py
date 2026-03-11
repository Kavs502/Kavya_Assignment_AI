# Student Performance.py
# Dataset : enhanced_student_habits_performance_dataset.csv
# Target  : dropout_risk  (Binary Classification)
# Outputs : 12 PNG figures saved to C:\Kavya_Assignment_AI\

import os
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics         import (classification_report, confusion_matrix,
                                      roc_curve, auc, ConfusionMatrixDisplay)

import subprocess, sys
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline      import Pipeline as ImbPipeline
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "imbalanced-learn"])
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline      import Pipeline as ImbPipeline

sns.set_theme(style="whitegrid", palette="muted")
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

OUT = r"C:\Kavya_Assignment_AI"


# STEP 1 - LOAD DATA

KEY_FEATURES = [
    "study_hours_per_day",
    "attendance_percentage",
    "mental_health_rating",
    "stress_level",
    "previous_gpa",
    "diet_quality",
    "motivation_level",
]
TARGET_COL = "dropout_risk"

FILE_PATH = r"C:\Kavya_Assignment_AI\archive (3).zip"
ZIP_INNER = "enhanced_student_habits_performance_dataset/enhanced_student_habits_performance_dataset.csv"
CSV_PATH  = r"C:\Kavya_Assignment_AI\enhanced_student_habits_performance_dataset\enhanced_student_habits_performance_dataset.csv"

if os.path.exists(FILE_PATH):
    with zipfile.ZipFile(FILE_PATH) as z:
        with z.open(ZIP_INNER) as f:
            df_raw = pd.read_csv(f)
    print(f"Loaded from ZIP -> {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
elif os.path.exists(CSV_PATH):
    df_raw = pd.read_csv(CSV_PATH)
    print(f"Loaded CSV -> {df_raw.shape[0]:,} rows x {df_raw.shape[1]} columns")
else:
    raise FileNotFoundError("Dataset not found. Place archive (3).zip in C:\\Kavya_Assignment_AI\\")


# STEP 2 - SHOW RAW DATA

print("\nSTEP 2 - RAW DATA")
print(df_raw.head())
print("\nShape         :", df_raw.shape)
print("Missing values:\n", df_raw.isnull().sum())
print("Data types    :\n", df_raw.dtypes)


# STEP 3 - SELECT 7 FEATURES + TARGET

print("\nSTEP 3 - SELECT 7 FEATURES + TARGET")
df = df_raw[KEY_FEATURES + [TARGET_COL]].copy()
print(f"Selected columns : {KEY_FEATURES + [TARGET_COL]}")
print(f"Shape            : {df.shape}")
print(df[TARGET_COL].value_counts())


# STEP 4 - ENCODE TARGET

print("\nSTEP 4 - ENCODE TARGET (No=0 / Yes=1)")
le = LabelEncoder()
df[TARGET_COL] = le.fit_transform(df[TARGET_COL])
print("Mapping :", dict(zip(le.classes_, le.transform(le.classes_))))
print(df[TARGET_COL].value_counts())


# STEP 5 - IDENTIFY CATEGORICAL FEATURES

print("\nSTEP 5 - IDENTIFY CATEGORICAL FEATURES")
CATEGORICAL_FEATURES = [c for c in KEY_FEATURES if df[c].dtype == "object"]
NUMERICAL_FEATURES   = [c for c in KEY_FEATURES if df[c].dtype != "object"]
print("Categorical :", CATEGORICAL_FEATURES)
print("Numerical   :", NUMERICAL_FEATURES)


# STEP 6 - ONE-HOT ENCODING

print("\nSTEP 6 - ONE-HOT ENCODING")
df_encoded = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=False)
print(f"Shape before OHE : {df.shape}  ->  after OHE : {df_encoded.shape}")
print(df_encoded.head(3))


# STEP 7 - NORMALIZE & PREPARE X / y

print("\nSTEP 7 - NORMALIZE & PREPARE X / y")
scaler = MinMaxScaler()
df_encoded[NUMERICAL_FEATURES] = scaler.fit_transform(df_encoded[NUMERICAL_FEATURES])

FEATURE_COLS = [c for c in df_encoded.columns if c != TARGET_COL]
X = df_encoded[FEATURE_COLS].values
y = df_encoded[TARGET_COL].values
print(f"X shape : {X.shape}  |  y shape : {y.shape}")
print(df_encoded[NUMERICAL_FEATURES].describe().round(3))


# STEP 8 - TRAIN / VAL / TEST SPLIT + SMOTE CLASS DISTRIBUTION PLOTS

print("\nSTEP 8 - SPLIT + SMOTE CLASS DISTRIBUTION")
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=RANDOM_STATE, stratify=y_temp)

print(f"Train : {X_train.shape[0]:,}  |  Val : {X_val.shape[0]:,}  |  Test : {X_test.shape[0]:,}")

smote = SMOTE(random_state=RANDOM_STATE)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"After SMOTE -> Class 0: {(y_train_sm==0).sum():,}  |  Class 1: {(y_train_sm==1).sum():,}")

# Figure 1 - class_distribution_before_smote.png
fig, ax = plt.subplots(figsize=(6, 4))
labels_b, counts_b = np.unique(y_train, return_counts=True)
bar_labels_b = ["No Dropout (0)" if l == 0 else "Dropout (1)" for l in labels_b]
bars = ax.bar(bar_labels_b, counts_b, color=["steelblue", "salmon"], edgecolor="black", width=0.4)
for bar, cnt in zip(bars, counts_b):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200, f"{cnt:,}", ha="center", fontsize=11)
ax.set_title("Class Distribution Before SMOTE", fontsize=13, fontweight="bold")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "class_distribution_before_smote.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: class_distribution_before_smote.png")

# Figure 2 - class_distribution_after_smote.png
fig, ax = plt.subplots(figsize=(6, 4))
labels_a, counts_a = np.unique(y_train_sm, return_counts=True)
bar_labels_a = ["No Dropout (0)" if l == 0 else "Dropout (1)" for l in labels_a]
bars = ax.bar(bar_labels_a, counts_a, color=["steelblue", "salmon"], edgecolor="black", width=0.4)
for bar, cnt in zip(bars, counts_a):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200, f"{cnt:,}", ha="center", fontsize=11)
ax.set_title("Class Distribution After SMOTE", fontsize=13, fontweight="bold")
ax.set_ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "class_distribution_after_smote.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: class_distribution_after_smote.png")


# STEP 9 - TRAIN ALL MODELS

print("\nSTEP 9 - TRAIN ALL MODELS")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print("Training LR Baseline...")
lr_baseline = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
lr_baseline.fit(X_train, y_train)

print("Training LR + SMOTE (GridSearchCV)...")
lr_smote_pipe = ImbPipeline([
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("lr",    LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))
])
lr_param_grid = {
    "lr__C":       [0.01, 0.1, 1, 10, 100],
    "lr__penalty": ["l1", "l2"],
    "lr__solver":  ["liblinear"]
}
lr_grid = GridSearchCV(lr_smote_pipe, lr_param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=0)
lr_grid.fit(X_train, y_train)
best_lr_smote = lr_grid.best_estimator_
print(f"LR SMOTE best params : {lr_grid.best_params_}  |  F1 : {lr_grid.best_score_:.4f}")

print("Training RF Baseline...")
rf_baseline = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
rf_baseline.fit(X_train, y_train)

print("Training RF + SMOTE (GridSearchCV)...")
rf_smote_pipe = ImbPipeline([
    ("smote", SMOTE(random_state=RANDOM_STATE)),
    ("rf",    RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
])
rf_param_grid = {
    "rf__n_estimators": [100, 150],
    "rf__max_depth":    [None, 10, 20],
}
rf_grid = GridSearchCV(rf_smote_pipe, rf_param_grid, cv=cv, scoring="f1", n_jobs=-1, verbose=0)
rf_grid.fit(X_train, y_train)
best_rf_smote = rf_grid.best_estimator_
print(f"RF SMOTE best params : {rf_grid.best_params_}  |  F1 : {rf_grid.best_score_:.4f}")


# STEP 10 - PREDICTIONS

print("\nSTEP 10 - PREDICTIONS")
y_pred_lr_base  = lr_baseline.predict(X_val)
y_prob_lr_base  = lr_baseline.predict_proba(X_val)[:, 1]

y_pred_lr_smote = best_lr_smote.predict(X_val)
y_prob_lr_smote = best_lr_smote.predict_proba(X_val)[:, 1]

y_pred_rf_base  = rf_baseline.predict(X_val)
y_prob_rf_base  = rf_baseline.predict_proba(X_val)[:, 1]

y_pred_rf_smote = best_rf_smote.predict(X_val)
y_prob_rf_smote = best_rf_smote.predict_proba(X_val)[:, 1]


# STEP 11 - CLASSIFICATION REPORTS + CONFUSION MATRICES + ROC CURVES

print("\nSTEP 11 - REPORTS, CONFUSION MATRICES & ROC CURVES")
CLASS_NAMES = ["No Dropout", "Dropout"]

print("\nLR Baseline")
print(classification_report(y_val, y_pred_lr_base,  target_names=CLASS_NAMES))

print("LR SMOTE")
print(classification_report(y_val, y_pred_lr_smote, target_names=CLASS_NAMES))

print("RF Baseline")
print(classification_report(y_val, y_pred_rf_base,  target_names=CLASS_NAMES))

print("RF SMOTE")
print(classification_report(y_val, y_pred_rf_smote, target_names=CLASS_NAMES))

# Figure 3 - confusion_lr_baseline.png
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_val, y_pred_lr_base),
                       display_labels=CLASS_NAMES).plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix - LR Baseline", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_lr_baseline.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_lr_baseline.png")

# Figure 4 - confusion_lr_smote.png
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_val, y_pred_lr_smote),
                       display_labels=CLASS_NAMES).plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Confusion Matrix - LR SMOTE", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_lr_smote.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_lr_smote.png")

# Figure 5 - confusion_rf_baseline.png
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_val, y_pred_rf_base),
                       display_labels=CLASS_NAMES).plot(ax=ax, colorbar=False, cmap="Oranges")
ax.set_title("Confusion Matrix - RF Baseline", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_rf_baseline.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_rf_baseline.png")

# Figure 6 - confusion_rf_smote.png
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_val, y_pred_rf_smote),
                       display_labels=CLASS_NAMES).plot(ax=ax, colorbar=False, cmap="Oranges")
ax.set_title("Confusion Matrix - RF SMOTE", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_rf_smote.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_rf_smote.png")

# Helper function to plot ROC curves
def plot_roc(y_true, prob_dict, title, save_path):
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["steelblue", "coral", "green", "purple"]
    for (name, probs), color in zip(prob_dict.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, probs)
        ax.plot(fpr, tpr, lw=2.5, color=color, label=f"{name}  (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1], "k--", lw=1.5, label="Random")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate",  fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

# Figure 7 - roc_lr.png
plot_roc(y_val,
         {"LR Baseline": y_prob_lr_base, "LR SMOTE": y_prob_lr_smote},
         "ROC Curve - Logistic Regression (Baseline vs SMOTE)",
         os.path.join(OUT, "roc_lr.png"))
print("Saved: roc_lr.png")

# Figure 8 - roc_rf.png
plot_roc(y_val,
         {"RF Baseline": y_prob_rf_base, "RF SMOTE": y_prob_rf_smote},
         "ROC Curve - Random Forest (Baseline vs SMOTE)",
         os.path.join(OUT, "roc_rf.png"))
print("Saved: roc_rf.png")


# STEP 12 - LR FEATURE COEFFICIENTS

print("\nSTEP 12 - LR FEATURE COEFFICIENTS")
lr_step      = best_lr_smote.named_steps["lr"]
coefficients = lr_step.coef_[0]

coef_df = pd.DataFrame({
    "Feature"    : FEATURE_COLS,
    "Coefficient": coefficients
}).sort_values("Coefficient", ascending=False).reset_index(drop=True)

coef_df["Direction"] = coef_df["Coefficient"].apply(
    lambda x: "Increases Dropout Risk" if x > 0 else "Decreases Dropout Risk")
print(coef_df.to_string(index=False))


# STEP 13 - COEFFICIENT DATAFRAME

print("\nSTEP 13 - COEFFICIENT DATAFRAME")
print(coef_df[["Feature", "Coefficient", "Direction"]].to_string(index=False))


# STEP 14 - PLOT LR COEFFICIENTS

print("\nSTEP 14 - PLOT LR COEFFICIENTS")

# Figure 9 - lr_coefficients.png
fig, ax = plt.subplots(figsize=(10, max(5, len(FEATURE_COLS) * 0.5)))
colors_bar = ["salmon" if c > 0 else "steelblue" for c in coef_df["Coefficient"]]
bars = ax.barh(coef_df["Feature"], coef_df["Coefficient"],
               color=colors_bar, edgecolor="black", linewidth=0.6)
ax.axvline(0, color="black", linewidth=1.2, linestyle="--")
ax.set_xlabel("Coefficient Value", fontsize=12)
ax.set_title("Feature Coefficients - LR SMOTE Model\n(Red = increases dropout risk  |  Blue = decreases dropout risk)",
             fontsize=13, fontweight="bold")
for bar, coef in zip(bars, coef_df["Coefficient"]):
    xpos = coef + (0.02 if coef >= 0 else -0.02)
    ax.text(xpos, bar.get_y() + bar.get_height()/2,
            f"{coef:.3f}", va="center",
            ha="left" if coef >= 0 else "right", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "lr_coefficients.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: lr_coefficients.png")

# Figure 10 - feature_importance_rf_smote.png
print("\nSTEP 14b - RF FEATURE IMPORTANCE")
rf_step     = best_rf_smote.named_steps["rf"]
importances = rf_step.feature_importances_
imp_df = pd.DataFrame({
    "Feature"   : FEATURE_COLS,
    "Importance": importances
}).sort_values("Importance", ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(10, max(5, len(FEATURE_COLS) * 0.5)))
sns.barplot(data=imp_df, x="Importance", y="Feature", palette="viridis", ax=ax)
ax.set_title("Feature Importance - RF SMOTE Model", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "feature_importance_rf_smote.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: feature_importance_rf_smote.png")


# STEP 15 - FINAL EVALUATION ON UNSEEN TEST SET

print("\nSTEP 15 - FINAL EVALUATION ON TEST SET (Best LR SMOTE)")
y_pred_test = best_lr_smote.predict(X_test)
y_prob_test = best_lr_smote.predict_proba(X_test)[:, 1]

print(f"Test set size : {X_test.shape[0]:,} samples\n")
print(classification_report(y_test, y_pred_test, target_names=CLASS_NAMES))

# Figure 11 - confusion_lr_smote_test.png
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred_test),
                       display_labels=CLASS_NAMES).plot(ax=ax, colorbar=False, cmap="Greens")
ax.set_title("Confusion Matrix - LR SMOTE (Test Set)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_lr_smote_test.png"), dpi=150, bbox_inches="tight")
plt.show()
print("Saved: confusion_lr_smote_test.png")

# Figure 12 - roc_lr_test.png
plot_roc(y_test,
         {"LR SMOTE (Test)": y_prob_test},
         "ROC Curve - LR SMOTE Final Test Evaluation",
         os.path.join(OUT, "roc_lr_test.png"))
print("Saved: roc_lr_test.png")


# SUMMARY

fpr_b, tpr_b, _ = roc_curve(y_val, y_prob_lr_base)
fpr_s, tpr_s, _ = roc_curve(y_val, y_prob_lr_smote)
fpr_t, tpr_t, _ = roc_curve(y_test, y_prob_test)

print("\nPIPELINE SUMMARY")
print(f"LR Best params        : {lr_grid.best_params_}")
print(f"RF Best params        : {rf_grid.best_params_}")
print(f"LR Baseline AUC (Val) : {auc(fpr_b, tpr_b):.4f}")
print(f"LR SMOTE    AUC (Val) : {auc(fpr_s, tpr_s):.4f}")
print(f"LR SMOTE    AUC (Test): {auc(fpr_t, tpr_t):.4f}")
print("\nAll 12 figures saved to C:\\Kavya_Assignment_AI\\")
print("Pipeline complete.")