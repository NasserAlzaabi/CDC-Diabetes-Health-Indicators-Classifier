import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.combine import SMOTEENN
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

# Load data
df = pd.read_csv("diabetes_012_health_indicators_BRFSS2015.csv")

X = df.drop("Diabetes_012", axis=1)
y = df["Diabetes_012"]

print(f"Original shape: {X.shape}")
print(f"Original distribution: {np.bincount(y)}")

# Feature engineering
print("\n=== Feature Engineering ===")

X_enhanced = X.copy()

# BMI interactions
X_enhanced['BMI_Age'] = X['BMI'] * X['Age']
X_enhanced['BMI_HighBP'] = X['BMI'] * X['HighBP']
X_enhanced['BMI_HighChol'] = X['BMI'] * X['HighChol']
X_enhanced['BMI_PhysActivity'] = X['BMI'] * (1 - X['PhysActivity'])

# Health risk scores
X_enhanced['CardioRisk'] = (X['HighBP'] * 2 + X['HighChol'] * 1.5 + 
                            X['HeartDiseaseorAttack'] * 3 + X['Stroke'] * 3)

X_enhanced['MetabolicRisk'] = (X['BMI'] * 0.1 + X['HighBP'] + X['HighChol'] + 
                               X['GenHlth'] * 0.5)

X_enhanced['LifestyleRisk'] = (X['Smoker'] + (1 - X['PhysActivity']) * 2 + 
                               X['Fruits'] * -0.5 + X['Veggies'] * -0.5 + 
                               X['HvyAlcoholConsump'])

# Age interactions
X_enhanced['Age_HighBP'] = X['Age'] * X['HighBP']
X_enhanced['Age_GenHlth'] = X['Age'] * X['GenHlth']

# Health metrics
X_enhanced['Health_Score'] = X['PhysHlth'] + X['MentHlth']
X_enhanced['Health_Diff'] = np.abs(X['PhysHlth'] - X['MentHlth'])

X_enhanced['Healthcare_Risk'] = X['NoDocbcCost'] * 2 + (1 - X['AnyHealthcare'])

# Polynomial features
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
top_features = X[['BMI', 'Age', 'GenHlth', 'HighBP', 'HighChol']].values
poly_features = poly.fit_transform(top_features)

for i in range(top_features.shape[1], poly_features.shape[1]):
    X_enhanced[f'poly_{i}'] = poly_features[:, i]

print(f"Enhanced shape: {X_enhanced.shape}")
print(f"Added {X_enhanced.shape[1] - X.shape[1]} new features")

# Balance classes with SMOTEENN
print("\n=== Advanced Data Balancing ===")

target_counts = {
    1: 180000,
    2: 213703
}

smoteenn = SMOTEENN(
    sampling_strategy=target_counts,
    random_state=42,
    smote=SMOTE(k_neighbors=5, random_state=42),
    n_jobs=-1
)

X_resampled, y_resampled = smoteenn.fit_resample(X_enhanced, y)

print(f"After SMOTEENN: {np.bincount(y_resampled)}")

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_resampled)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y_resampled,
    test_size=0.20,
    random_state=42,
    stratify=y_resampled
)

print(f"\nTrain shape: {X_train.shape}")
print(f"Test shape: {X_test.shape}")

# Train CatBoost
print("\n=== Training Optimized CatBoost ===")

model = CatBoostClassifier(
    iterations=3000,
    depth=12,
    learning_rate=0.02,
    loss_function="MultiClass",
    eval_metric="TotalF1",
    task_type="GPU",
    devices='0',
    l2_leaf_reg=10,
    random_strength=1.5,
    border_count=254,
    min_data_in_leaf=5,
    max_leaves=128,
    grow_policy='Lossguide',
    boosting_type='Plain',
    auto_class_weights='Balanced',
    random_seed=42,
    verbose=200,
    early_stopping_rounds=100,
    use_best_model=True,
    gpu_ram_part=0.95
)

model.fit(
    X_train, y_train,
    eval_set=(X_test, y_test),
    plot=False
)

# Evaluation
print("\n=== Model Evaluation ===")

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)

y_test_array = np.array(y_test)
y_pred_array = np.array(y_pred).flatten()

# Classification report
print("\nClassification Report:\n")

for class_idx, class_name in enumerate(["Class 0 (Healthy)", "Class 1 (Pre)", "Class 2 (Diabetes)"]):
    mask = y_test_array == class_idx
    y_true_class = y_test_array[mask]
    y_pred_class = y_pred_array[mask]
    
    precision = np.sum(y_pred_class == class_idx) / np.sum(y_pred_array == class_idx) if np.sum(y_pred_array == class_idx) > 0 else 0
    recall = np.sum(y_pred_class == class_idx) / len(y_true_class) if len(y_true_class) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print(f"{class_name:<20} precision: {precision:.4f}   recall: {recall:.4f}   f1-score: {f1:.4f}")

accuracy = np.mean(y_pred_array == y_test_array)
print(f"\n{'Accuracy':<20} {accuracy:.4f}")

# Confusion matrix
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test_array, y_pred_array)
print(cm)

print("\nConfusion Matrix (with percentages):")
cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
for i in range(3):
    row_str = ""
    for j in range(3):
        row_str += f"{cm[i,j]:6d} ({cm_percent[i,j]*100:5.1f}%)  "
    print(row_str)

# ROC-AUC
auc_ovr = roc_auc_score(y_test_array, y_proba, multi_class='ovr')
auc_ovo = roc_auc_score(y_test_array, y_proba, multi_class='ovo')
print(f"\nROC-AUC (One-vs-Rest): {auc_ovr:.4f}")
print(f"ROC-AUC (One-vs-One):  {auc_ovo:.4f}")

# Feature importance
print("\n=== Top 20 Most Important Features ===")
feature_names = list(X_enhanced.columns)
feature_importance = model.get_feature_importance()
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': feature_importance
}).sort_values('importance', ascending=False)

for idx, row in importance_df.head(20).iterrows():
    print(f"{row['feature']:<30} {row['importance']:>8.2f}")

# Class-specific accuracy
print("\n=== Class-Specific Analysis ===")
for class_idx in range(3):
    class_mask = y_test_array == class_idx
    class_correct = np.sum((y_test_array[class_mask] == y_pred_array[class_mask]))
    class_total = np.sum(class_mask)
    class_accuracy = class_correct / class_total if class_total > 0 else 0
    print(f"Class {class_idx} accuracy: {class_accuracy:.4f} ({class_correct}/{class_total})")
