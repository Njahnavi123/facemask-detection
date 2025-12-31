import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
import pickle

# Load dataset
data = pd.read_csv("dataset/mask_data.csv")

X = data.drop("label", axis=1)
y = data["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = GaussianNB()
model.fit(X_train, y_train)

# Save model
with open("model/mask_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved successfully.")
