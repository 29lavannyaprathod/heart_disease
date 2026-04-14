import pandas as pd
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load data
data = pd.read_csv("data/heart.csv")

# Remove missing values
data = data.dropna()

# Separate target
y = data["num"]
X = data.drop("num", axis=1)

# Convert categorical → numeric
X = pd.get_dummies(X)

# Save column names (VERY IMPORTANT)
columns = X.columns

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model (simple)
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Accuracy
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))

# Create model folder
if not os.path.exists("model"):
    os.makedirs("model")

# Save model + columns
pickle.dump(model, open("model/heart_model.pkl", "wb"))
pickle.dump(columns, open("model/columns.pkl", "wb"))

print("✅ Everything saved successfully")