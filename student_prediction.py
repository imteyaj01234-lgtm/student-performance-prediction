import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
df = pd.read_csv("student_data.csv")

X = df[["StudyHours", "Attendance", "PreviousMarks"]]
y = df["FinalMarks"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

print("Predicted Marks:", predictions)
print("Actual Marks:", y_test.values)

print("MAE:", mean_absolute_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# Example prediction
new_student = [[6, 85, 72]]
print("Example predicted final marks:", model.predict(new_student)[0])
