import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

# --- CSV path
csv_path = r"C:\Users\Muthu Chandiga\Downloads\house_price.csv"

# --- Load data
df = pd.read_csv(csv_path)

# --- Select features and target based on your CSV
X = df[["Area_in_Marla", "bedrooms", "baths"]]
y = df["price"]

# --- Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# --- Train model
model = LinearRegression()
model.fit(X_train, y_train)

# --- Predict
predictions = model.predict(X_test)

# --- Evaluate
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)

print(f"Mean Absolute Error: {mae:.2f}")
print(f"Mean Squared Error: {mse:.2f}")

# --- Create DataFrame for comparison
compare = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': predictions
}).reset_index(drop=True)

# --- Plot (Only Two Comparison Lines)
plt.figure(figsize=(10,5))
plt.plot(compare['Actual Price'][:50], label='Actual Price', color='blue', linewidth=2)
plt.plot(compare['Predicted Price'][:50], label='Predicted Price', color='red', linestyle='--', linewidth=2)
plt.title('Predicted vs Actual House Prices')
plt.xlabel('Sample')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
