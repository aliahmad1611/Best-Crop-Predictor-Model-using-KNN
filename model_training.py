import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# ==========================================
# 1. LOAD & CLEAN DATA
# ==========================================
print("🔄 Loading Dataset...")
df = pd.read_csv('crop_recommendation.csv')

# Drop missing values (if any)
if df.isnull().sum().sum() > 0:
    df = df.dropna()

# Drop duplicates (if any)
if df.duplicated().sum() > 0:
    df = df.drop_duplicates()

print(f"✅ Data Loaded & Cleaned. Shape: {df.shape}")

# ==========================================
# 2. SEPARATE FEATURES & TARGET
# ==========================================
X = df.drop('label', axis=1)  # The Soil Data (N, P, K, pH, etc.)
y = df['label']               # The Crop Name (Rice, Maize, etc.)

# ==========================================
# 3. ENCODE TARGET (Words -> Numbers)
# ==========================================
# Convert "Rice", "Maize" into 0, 1, 2...
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Print a few examples to verify
print(f"✅ Target Encoded. {len(le.classes_)} unique crops found.")

# ==========================================
# 4. SPLIT DATA (Stratified)
# ==========================================
# We use stratify=y to make sure every crop type is represented in training
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"✅ Data Split: {X_train.shape[0]} Training rows, {X_test.shape[0]} Test rows.")

# ==========================================
# 5. FEATURE SCALING (Crucial for KNN)
# ==========================================
# Squash all values (Rainfall=2000 vs pH=6) into the same range
scaler = StandardScaler()

# Learn from Train, Apply to Test
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Data Scaled (StandardScaler applied).")

# ==========================================
# 6. TRAIN KNN MODEL
# ==========================================
print("⏳ Training KNN Model (n_neighbors=5)...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# ==========================================
# 7. EVALUATE PERFORMANCE
# ==========================================
y_pred = knn.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print("------------------------------------------------")
print(f"🎉 FINAL MODEL ACCURACY: {accuracy * 100:.2f}%")
print("------------------------------------------------")

# ==========================================
# 8. SAVE THE BRAINS 💾
# ==========================================
# We save the Model, the Scaler (for math), and the Encoder (for names)
joblib.dump(knn, 'agri_model.pkl')
joblib.dump(scaler, 'agri_scaler.pkl')
joblib.dump(le, 'label_encoder.pkl')

print("💾 Files Saved Successfully:")
print("   - agri_model.pkl")
print("   - agri_scaler.pkl")
print("   - label_encoder.pkl")
print("✅ Ready for Website Integration!")