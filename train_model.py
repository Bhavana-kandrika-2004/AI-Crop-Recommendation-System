import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# --------------------------------------------
# Load Dataset
# --------------------------------------------
df = pd.read_csv("crop_dataset.csv")

X = df.drop("label", axis=1)
y = df["label"]

# --------------------------------------------
# Encode Crop Labels
# --------------------------------------------
le = LabelEncoder()
y = le.fit_transform(y)

# --------------------------------------------
# Train Test Split
# --------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------------------------
# Define Models
# --------------------------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        eval_metric="mlogloss"
    )
}

best_model = None
best_accuracy = 0
best_model_name = ""

# --------------------------------------------
# Train & Evaluate Models
# --------------------------------------------
print("\n====== MODEL COMPARISON ======\n")

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"{name}")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print("--------------------------------")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name


# --------------------------------------------
# Save Best Model
# --------------------------------------------
pickle.dump(best_model, open("model.pkl", "wb"))
pickle.dump(le, open("label_encoder.pkl", "wb"))

print("\nBest Model Selected:", best_model_name)
print("Best Accuracy:", best_accuracy)

print("\nModel saved successfully as model.pkl")