import pickle

# Load trained model
with open("model/mask_model.pkl", "rb") as f:
    model = pickle.load(f)

print("Enter 4 numeric values (0 or 1) for prediction:")

features = []
for i in range(4):
    value = int(input(f"Feature {i+1}: "))
    features.append(value)

prediction = model.predict([features])

if prediction[0] == "mask":
    print("Result: Person is wearing a mask.")
else:
    print("Result: Person is NOT wearing a mask.")
