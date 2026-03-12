import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# 
# STEP 1: Generate Synthetic Dataset
# (matches the exact Kaggle schema)
# 
np.random.seed(42)
n = 10000

hours_studied              = np.random.randint(1, 10, n)
previous_scores            = np.random.randint(40, 99, n)
extracurricular_activities = np.random.choice(["Yes", "No"], n)
sleep_hours                = np.random.randint(4, 10, n)
sample_papers_practiced    = np.random.randint(0, 10, n)

# Realistic Performance Index (10-100)
performance_index = (
    2.5 * hours_studied
    + 0.5 * previous_scores
    + 1.5 * (extracurricular_activities == "Yes").astype(int)
    + 0.8 * sleep_hours
    + 1.2 * sample_papers_practiced
    + np.random.normal(0, 5, n)
)
performance_index = np.clip(performance_index, 10, 100).round(2)

data = pd.DataFrame({
    "Hours Studied":                    hours_studied,
    "Previous Scores":                  previous_scores,
    "Extracurricular Activities":       extracurricular_activities,
    "Sleep Hours":                      sleep_hours,
    "Sample Question Papers Practiced": sample_papers_practiced,
    "Performance Index":                performance_index,
})

# Save for reference
data.to_csv("Student_Performance.csv", index=False)
print("Dataset ready - 10,000 rows loaded.\n")

# 
# STEP 2: Inspect Dataset
# 
print(" First 5 rows ")
print(data.head(), "\n")
print(" Dataset Info ")
print(data.info(), "\n")

# 
# STEP 3: Preprocessing
# 
# Check missing values
print(" Missing Values ")
print(data.isnull().sum(), "\n")

# Encode categorical column
data["Extracurricular Activities"] = data["Extracurricular Activities"].map({"Yes": 1, "No": 0})

# 
# STEP 4: Feature Selection
# 
X = data[["Hours Studied", "Previous Scores",
          "Extracurricular Activities",
          "Sleep Hours", "Sample Question Papers Practiced"]]
y = data["Performance Index"]

# 
# STEP 5: Train-Test Split (80/20)
# 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}\n")

# 
# STEP 6: Train Model
# 
model = LinearRegression()
model.fit(X_train, y_train)
print("Model trained.\n")

# 
# STEP 7: Predictions
# 
predictions = model.predict(X_test)

# 
# STEP 8: Evaluation
# 
r2  = r2_score(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)

print(" Model Evaluation ")
print(f"R2 Score : {r2:.4f}   (closer to 1.0 = better)")
print(f"MSE      : {mse:.4f}")
print(f"RMSE     : {rmse:.4f}  (avg prediction error in marks)\n")

# Feature importance
print(" Feature Coefficients ")
for feat, coef in zip(X.columns, model.coef_):
    print(f"  {feat:<40} {coef:+.4f}")
print(f"  {'Intercept':<40} {model.intercept_:+.4f}\n")

# Sample predictions
print(" Sample Predictions ")
print(f"{'Actual':<10} {'Predicted':<10} {'Error':<10}")
for actual, pred in zip(y_test[:8], predictions[:8]):
    print(f"{actual:<10.1f} {pred:<10.1f} {abs(actual - pred):<10.2f}")

# 
# STEP 9: Visualizations
# 
fig = plt.figure(figsize=(16, 12))
fig.suptitle("Student Performance Prediction - ML Results", fontsize=16, fontweight="bold", y=0.98)
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# Plot 1: Actual vs Predicted
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test, predictions, alpha=0.3, color="#4C72B0", s=10)
ax1.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r--", lw=2, label="Perfect Fit")
ax1.set_xlabel("Actual Performance Index")
ax1.set_ylabel("Predicted Performance Index")
ax1.set_title("Actual vs Predicted")
ax1.legend()

# Plot 2: Residuals
residuals = y_test.values - predictions
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(predictions, residuals, alpha=0.3, color="#DD8452", s=10)
ax2.axhline(0, color="red", linestyle="--", lw=2)
ax2.set_xlabel("Predicted Values")
ax2.set_ylabel("Residuals")
ax2.set_title("Residual Plot")

# Plot 3: Feature Coefficients
ax3 = fig.add_subplot(gs[1, 0])
features_short = ["Hours\nStudied", "Previous\nScores", "Extra-\ncurricular", "Sleep\nHours", "Sample\nPapers"]
colors = ["#55A868" if c > 0 else "#C44E52" for c in model.coef_]
bars = ax3.bar(features_short, model.coef_, color=colors, edgecolor="white")
ax3.set_ylabel("Coefficient Value")
ax3.set_title("Feature Impact on Performance")
ax3.axhline(0, color="black", lw=0.8)
for bar, val in zip(bars, model.coef_):
    ax3.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + (0.05 if val >= 0 else -0.15),
             f"{val:.2f}", ha="center", fontsize=9)

# Plot 4: Error Distribution
ax4 = fig.add_subplot(gs[1, 1])
ax4.hist(residuals, bins=50, color="#8172B3", edgecolor="white", alpha=0.85)
ax4.axvline(0, color="red", linestyle="--", lw=2)
ax4.set_xlabel("Prediction Error")
ax4.set_ylabel("Frequency")
ax4.set_title(f"Error Distribution  (RMSE = {rmse:.2f})")

# Metrics box
fig.text(0.5, 0.01,
         f"R2 = {r2:.4f}   |   MSE = {mse:.2f}   |   RMSE = {rmse:.2f}",
         ha="center", fontsize=12,
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f0f0", edgecolor="gray"))

plt.savefig("results.png", dpi=150, bbox_inches="tight")
print("\nVisualization saved as results.png")
