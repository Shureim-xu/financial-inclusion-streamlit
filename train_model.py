# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib
import warnings
warnings.filterwarnings("ignore")

#CONFIG 
CSV_PATH = "Financial_inclusion_dataset.csv"   
TARGET = "bank_account"
MODEL_OUT = "model_pipeline.joblib"
RANDOM_STATE = 42

df = pd.read_csv(CSV_PATH)

# Drop columns that shouldn't be used as predictors
# uniqueid is an identifier drop it.
if "uniqueid" in df.columns:
    df = df.drop(columns=["uniqueid"])

# Convert target to binary 0/1 (No -> 0, Yes -> 1)
df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})

# Features / labels
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Identify numerical and categorical columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

# Example: year is numeric but could be treated as categorical if desired.
# The pipeline below will handle both types.

# Preprocessing pipelines
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))

])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# Classifier (start with RandomForest)
clf = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", clf)
])

# Train/test split (stratify because of class imbalance)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Fit
print("Training model...")
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

print("\nClassification report:")
print(classification_report(y_test, y_pred, digits=4))
if y_proba is not None:
    try:
        auc = roc_auc_score(y_test, y_proba)
        print(f"\nROC AUC: {auc:.4f}")
    except Exception:
        pass

print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the whole pipeline (preprocessor + model)
joblib.dump(pipeline, MODEL_OUT)
print(f"\nSaved pipeline to: {MODEL_OUT}")

# Show feature names after preprocessing (helpful for debugging / streamlit inputs)
# If we need the transformed feature names, we can extract from ColumnTransformer
def get_feature_names(preprocessor):
    # Works because we use OneHotEncoder(sparse=False)
    feature_names = []
    for name, transformer, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(transformer, "named_steps") and "ohe" in transformer.named_steps:
            ohe = transformer.named_steps["ohe"]
            imputed_cols = cols
            ohe_names = ohe.get_feature_names_out(imputed_cols)
            feature_names.extend(ohe_names.tolist())
        elif hasattr(transformer, "named_steps") and "scaler" in transformer.named_steps:
            feature_names.extend(cols)
        else:
            try:
                feature_names.extend(cols)
            except:
                pass
    return feature_names

try:
    feat_names = get_feature_names(preprocessor)
    print(f"\nNumber of features after preprocessing: {len(feat_names)}")
except Exception:
    pass
