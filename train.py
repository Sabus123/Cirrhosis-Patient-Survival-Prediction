
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score,
    GridSearchCV
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

RANDOM_STATE = 42

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv("cirrhosis.csv")

print(df.head())
print("Dataset Shape:", df.shape)

# -------------------------------
# 2. Target Creation
# -------------------------------
df["Target"] = df["Status"].map({
    "C": 0,
    "CL": 0,
    "D": 1
})

df = df.dropna(subset=["Target"])
df = df.dropna(subset=["Stage"])
df = df.drop(columns=["ID"])

print(df["Target"].value_counts())

# -------------------------------
# 3. Feature & Target Split
# -------------------------------
X = df.drop(columns=["Target", "Status"])
y = df["Target"]

# -------------------------------
# 4. Feature Types
# -------------------------------
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# -------------------------------
# 5. Preprocessing Pipelines
# -------------------------------
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, numerical_features),
    ("cat", cat_pipeline, categorical_features)
])

# -------------------------------
# 6. Model Definition
# -------------------------------
rf = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42
)

gb = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.05,
    random_state=42
)

lr = LogisticRegression(max_iter=1000)

voting_model = VotingClassifier(
    estimators=[
        ("rf", rf),
        ("gb", gb),
        ("lr", lr)
    ],
    voting="soft"
)

pipeline = Pipeline([
    ("preprocessing", preprocessor),
    ("model", voting_model)
])

# -------------------------------
# 7. Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=RANDOM_STATE
)

# -------------------------------
# 8. Cross Validation
# -------------------------------
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE
)

cv_scores = cross_val_score(
    pipeline,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy"
)

print("CV Scores:", cv_scores)
print("Mean CV Accuracy:", cv_scores.mean())
print("Std Dev:", cv_scores.std())

# -------------------------------
# 9. Hyperparameter Tuning
# -------------------------------
param_grid = {
    "model__rf__n_estimators": [200, 300],
    "model__gb__learning_rate": [0.05, 0.1],
    "model__gb__n_estimators": [150, 200]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(X_train, y_train)

print("Best Params:", grid.best_params_)
print("Best CV Score:", grid.best_score_)

# -------------------------------
# 10. Best Model & Evaluation
# -------------------------------
best_model = grid.best_estimator_

y_pred = best_model.predict(X_test)

print("Test Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# 11. Save Model
# -------------------------------


joblib.dump(best_model, "survival_ensemble_model.pkl")
print("Model saved successfully")
