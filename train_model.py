
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# 1. Load public dataset
data = pd.read_csv("data/placements.csv")

print("Dataset shape:", data.shape)
print("\nColumns:")
print(data.columns.tolist())

# 2. Define target column
target_column = "PlacementStatus"

# 3. Define input features
features = [
    "CGPA",
    "Internships",
    "Projects",
    "Workshops/Certifications",
    "AptitudeTestScore",
    "SoftSkillsRating",
    "ExtracurricularActivities",
    "PlacementTraining",
    "SSC_Marks",
    "HSC_Marks"
]

# 4. Separate X and y
X = data[features]

y = (
    data[target_column]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "placed": 1,
        "notplaced": 0,
        "not placed": 0
    })
)

# Remove rows with unknown target labels
valid_rows = y.notna()

X = X.loc[valid_rows]
y = y.loc[valid_rows]

# 5. Identify numerical and categorical columns
numeric_features = [
    "CGPA",
    "Internships",
    "Projects",
    "Workshops/Certifications",
    "AptitudeTestScore",
    "SoftSkillsRating",
    "SSC_Marks",
    "HSC_Marks"
]

categorical_features = [
    "ExtracurricularActivities",
    "PlacementTraining"
]

# 6. Preprocess numerical features
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# 7. Preprocess categorical features
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# 8. Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# 9. Create complete ML pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# 10. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 11. Train model
model.fit(X_train, y_train)

# 12. Make predictions
y_pred = model.predict(X_test)

# 13. Evaluate model
print("\nModel Evaluation")
print("--------------------")

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 14. Save model
joblib.dump(
    {
        "model": model,
        "features": features
    },
    "models/placement_model.pkl"
)

print("\nModel saved successfully!")
