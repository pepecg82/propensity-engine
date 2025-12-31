import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib

# 1. LOAD DATA
# Dataset: Online Shoppers Purchasing Intention Dataset (UCI)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv"
print(f"Downloading data from {url}...")
df = pd.read_csv(url)

# 2. PREPROCESSING
# We need to turn text columns into numbers (One-Hot Encoding)
# This turns 'Month' -> 'Month_Feb', 'Month_Mar', etc.
df_encoded = pd.get_dummies(df, columns=['Month', 'VisitorType', 'Weekend'], dtype=int)

# Force target to be 0 or 1 (False/True -> 0/1)
y = df_encoded['Revenue'].astype(int)
X = df_encoded.drop('Revenue', axis=1)

# 3. SPLIT DATA
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. TRAIN (The Chef cooks)
print("Training the Propensity Engine...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. EVALUATE
# We calculate 'AUC' (Area Under Curve) because in marketing, 
# ranking buyers (high probability) is more important than just raw Yes/No accuracy.
probs = model.predict_proba(X_test)[:, 1] # Get probability of "1" (Purchase)
auc_score = roc_auc_score(y_test, probs)

print(f"Training Complete.")
print(f"AUC Score: {auc_score:.3f} (0.5 is random guessing, 1.0 is perfect)")

# 6. SAVE ARTIFACTS
# We create a dictionary to save both the model AND the feature list.
# This is crucial for the API to know exactly which columns to expect.
artifacts = {
    "model": model,
    "features": X.columns.tolist()
}

joblib.dump(artifacts, 'propensity_model.pkl')
print("Model and feature list saved to 'propensity_model.pkl'")