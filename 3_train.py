import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Training the Football Match Prediction Model...\n")

# 1. Load the engineered dataset
df = pd.read_csv("engineered_matches.csv")

# 2. Select input features (X) and target label (y)
feature_cols = [
    "HomeElo",
    "AwayElo",
    "EloDiff",
    "Home_RecentForm_GD",
    "Away_RecentForm_GD",
]

X = df[feature_cols]
y = df["Target_HomeWin"]

# 3. Chronological Train-Test Split (80% train, 20% test)
split_idx = int(len(df) * 0.80)

X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Training on {len(X_train)} matches | Testing on {len(X_test)} matches")

# 4. Train the Random Forest Model
model = RandomForestClassifier(
    n_estimators=100, max_depth=5, random_state=42
)
model.fit(X_train, y_train)

# 5. Make predictions on test matches
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 45)
print(f" Model Accuracy on Unseen Matches: {accuracy * 100:.2f}%")
print("=" * 45)

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=["Not Home Win", "Home Win"]))

print("--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))

# 6. Check Feature Importances
print("\n--- Feature Importances ---")
for col, imp in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: x[1], reverse=True):
    print(f"{col:<20}: {imp:.4f}")

# 7. Save the trained model artifact
joblib.dump(model, "football_model.pkl")
print("\n Model saved to 'football_model.pkl' successfully!")