import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    RocCurveDisplay
)

# 1. Load Dataset
df = pd.read_csv("customer_churn.csv")

# 2. Separate Features and Target
X = df.drop(columns=["customer_id", "churned"])
y = df["churned"]

# 3. Encode Categorical Features
X = pd.get_dummies(X, columns=["plan_type"], dtype=int)

# 4. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 5. Define Models
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        random_state=42
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(probability=True))
    ])
}

# 6. Define Hyperparameters
params = {
    "Logistic Regression": {
        "model__C": [0.1, 1, 10]
    },
    "Decision Tree": {
        "max_depth": [2, 3, 5],
        "min_samples_split": [2, 3]
    },
    "Random Forest": {
        "n_estimators": [50, 100],
        "max_depth": [2, 3, None]
    },
    "SVM": {
        "model__C": [0.1, 1, 10],
        "model__kernel": ["linear", "rbf"]
    }
}

# 7. Cross Validation
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=42
)

results = []
best_models = {}

# 8. Model Training and Tuning
for name, model in models.items():

    search = GridSearchCV(
        model,
        params[name],
        cv=cv,
        scoring="f1",
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    best_models[name] = best_model

    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_test, probabilities
        )
    })

# 9. Model Comparison
comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(comparison)

# 10. Select Champion Model
champion_name = comparison.loc[
    comparison["F1 Score"].idxmax(), "Model"
]

champion_model = best_models[champion_name]

print("\nChampion Model:", champion_name)

# 11. Confusion Matrix
pred = champion_model.predict(X_test)

sns.heatmap(
    confusion_matrix(y_test, pred),
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Champion Model Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 12. ROC-AUC Curve
plt.figure(figsize=(8, 6))

for name, model in best_models.items():
    RocCurveDisplay.from_estimator(
        model,
        X_test,
        y_test,
        name=name
    )

plt.title("ROC-AUC Model Comparison")
plt.show()

# 13. Save Champion Model
joblib.dump(
    champion_model,
    "champion_model.pkl"
)

print("Champion model saved successfully!")