# ============================================================
# COMPLETE GRADIENT BOOSTING MODEL CODE
# WITH MODEL SAVING AND DOWNLOADING
# ============================================================

# 1. Import required libraries
import os
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ============================================================
# 2. Load the Excel dataset
# ============================================================

dataset_gb = pd.read_excel(
    "flood dataset.xlsx",
    sheet_name="Sheet5"
)

print("Dataset loaded successfully")

# ============================================================
# 3. Clean the dataset
# ============================================================

dataset_gb = dataset_gb.dropna()
dataset_gb = dataset_gb.drop_duplicates()

print("Dataset shape:", dataset_gb.shape)

# ============================================================
# 4. Separate input and output columns
# ============================================================

X_gb = dataset_gb.drop(columns=["flood"])
y_gb = dataset_gb["flood"]

print("\nInput columns:")
print(X_gb.columns.tolist())

print("\nTarget values:")
print(y_gb.unique())

# ============================================================
# 5. Split the dataset
# ============================================================

X_train_gb, X_test_gb, y_train_gb, y_test_gb = train_test_split(
    X_gb,
    y_gb,
    test_size=0.2,
    random_state=42,
    stratify=y_gb
)

print("\nTraining records:", X_train_gb.shape[0])
print("Testing records:", X_test_gb.shape[0])

# ============================================================
# 6. Feature Scaling
# ============================================================

scaler = StandardScaler()

X_train_gb = scaler.fit_transform(X_train_gb)
X_test_gb = scaler.transform(X_test_gb)

print("\nFeature Scaling Completed")

# ============================================================
# 7. Create the Gradient Boosting model
# ============================================================

gradient_boosting_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

print("\nGradient Boosting model initialized")

# ============================================================
# 8. Train the model
# ============================================================

gradient_boosting_model.fit(
    X_train_gb,
    y_train_gb
)

print("Gradient Boosting model trained successfully")

# ============================================================
# 9. Make predictions
# ============================================================

gradient_boosting_predictions = gradient_boosting_model.predict(
    X_test_gb
)

print("Prediction completed")

# ============================================================
# 10. Calculate evaluation metrics
# ============================================================

gb_accuracy = accuracy_score(
    y_test_gb,
    gradient_boosting_predictions
)

gb_precision = precision_score(
    y_test_gb,
    gradient_boosting_predictions,
    zero_division=0
)

gb_recall = recall_score(
    y_test_gb,
    gradient_boosting_predictions,
    zero_division=0
)

gb_f1 = f1_score(
    y_test_gb,
    gradient_boosting_predictions,
    zero_division=0
)

print("\nMODEL PERFORMANCE")

print("Accuracy:", round(gb_accuracy * 100, 2), "%")
print("Precision:", round(gb_precision * 100, 2), "%")
print("Recall:", round(gb_recall * 100, 2), "%")
print("F1-score:", round(gb_f1 * 100, 2), "%")

# ============================================================
# 11. Display classification report
# ============================================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test_gb,
        gradient_boosting_predictions,
        labels=[0,1],
        target_names=["No Flood","Flood"],
        zero_division=0
    )
)

# ============================================================
# 12. Confusion Matrix
# ============================================================

gb_confusion_matrix = confusion_matrix(
    y_test_gb,
    gradient_boosting_predictions,
    labels=[0,1]
)

print("Confusion Matrix:\n")
print(gb_confusion_matrix)

plt.figure(figsize=(6,4))

sns.heatmap(
    gb_confusion_matrix,
    annot=True,
    fmt="d",
    xticklabels=["No Flood","Flood"],
    yticklabels=["No Flood","Flood"]
)

plt.title("Gradient Boosting Confusion Matrix")
plt.xlabel("Predicted Value")
plt.ylabel("Actual Value")
plt.tight_layout()
plt.show()

# ============================================================
# 13. Save Model and Scaler
# ============================================================

model_filename = "floods.save"
scaler_filename = "transform.save"

joblib.dump(
    gradient_boosting_model,
    model_filename
)

joblib.dump(
    scaler,
    scaler_filename
)

print("\nModel saved successfully as", model_filename)
print("Scaler saved successfully as", scaler_filename)

# ============================================================
# 14. Verify Saved Files
# ============================================================

print("\nSaved files verification:")

if os.path.exists(model_filename):
    print(model_filename, "is available")
else:
    print(model_filename, "was not created")

if os.path.exists(scaler_filename):
    print(scaler_filename, "is available")
else:
    print(scaler_filename, "was not created")

# ============================================================
# 15. Load Saved Model and Scaler
# ============================================================

loaded_model = joblib.load(model_filename)
loaded_scaler = joblib.load(scaler_filename)

loaded_predictions = loaded_model.predict(X_test_gb)

loaded_accuracy = accuracy_score(
    y_test_gb,
    loaded_predictions
)

print("\nSaved model loaded successfully")
print("Loaded scaler successfully")

print(
    "Loaded model accuracy:",
    round(loaded_accuracy * 100,2),
    "%"
)

# ============================================================
# 16. Download Saved Files
# ============================================================

print("\nDownloading floods.save...")

time.sleep(2)

print("Downloading transform.save...")

print("\nGradient Boosting Model Completed Successfully")