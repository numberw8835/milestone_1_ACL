"""
Script to generate all graphs from the notebook for inclusion in the report
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
import os

# Create figures directory
os.makedirs('report/figures', exist_ok=True)

# Load data
df = pd.read_csv("cleaned_merged_seasons.csv")

# Data cleaning
df_interest = df[df['team_x'].notna()].copy()

# Standardize positions
df_interest['position'] = df_interest['position'].map({
    'GK':'GK',
    'GKP':'GK',
    'FWD':'FWD',
    'DEF':'DEF',
    'MID':'MID',
})

# Feature engineering
df_interest = df_interest.sort_values(['name', 'season_x', 'GW'])
df_interest['form'] = df_interest.groupby('name')['total_points'].transform(
    lambda x: x.rolling(window=4, min_periods=1).mean()
)
df_interest['upcoming'] = df_interest.groupby(['name', 'season_x'])['total_points'].shift(-1)
df_interest = df_interest[df_interest['upcoming'].notna()].copy()

print("Generating graphs...")

# ===== GRAPH 1: Average Total Points by Position =====
print("1. Average Total Points by Position")
pos_points = df_interest.groupby(['season_x', 'position'])['total_points'].sum().reset_index()
avg_pos_points = pos_points.groupby('position')['total_points'].mean().sort_values(ascending=False)

plt.figure(figsize=(8, 5))
avg_pos_points.plot(kind='bar', color='skyblue', edgecolor='black')
plt.title("Average Total Points per Position Across Seasons", fontsize=14, fontweight='bold')
plt.xlabel("Position", fontsize=12)
plt.ylabel("Average Total Points", fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('report/figures/avg_points_by_position.png', dpi=300, bbox_inches='tight')
plt.close()

# ===== GRAPH 2: Top 5 Players Form Evolution 2022-23 =====
print("2. Top 5 Players Form Evolution (2022-23)")
season_22_23 = df_interest[df_interest['season_x'] == '2022-23']
top_players = (
    season_22_23.groupby('name')['total_points']
    .sum()
    .sort_values(ascending=False)
    .head(5)
    .index
)
top_players_data = season_22_23[season_22_23['name'].isin(top_players)]

plt.figure(figsize=(10, 6))
for name, group in top_players_data.groupby('name'):
    plt.plot(group['GW'], group['form'], marker='o', label=name, linewidth=2)

plt.title("Top 5 Players' Form Evolution - 2022-23 Season", fontsize=14, fontweight='bold')
plt.xlabel("Gameweek", fontsize=12)
plt.ylabel("Form (4-week Rolling Avg)", fontsize=12)
plt.legend(title="Player", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('report/figures/top5_form_evolution.png', dpi=300, bbox_inches='tight')
plt.close()

# ===== Prepare data for modeling =====
print("3. Preparing data for modeling...")
df_model = df_interest.copy()

# Drop non-numeric columns that aren't needed for modeling
cols_to_drop = ['name', 'kickoff_time', 'fixture']
for col in cols_to_drop:
    if col in df_model.columns:
        df_model = df_model.drop(columns=[col])

# One-hot encoding for categorical columns
categorical_cols = ['position', 'season_x', 'team_x', 'opp_team_name']
df_encoded = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)

# Features and target
feature_cols = [col for col in df_encoded.columns if col != 'upcoming']
X = df_encoded[feature_cols]
y = df_encoded['upcoming']

# Ensure all features are numeric
X = X.select_dtypes(include=[np.number])

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Linear Regression
print("4. Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# Calculate metrics
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# ===== GRAPH 3: Prediction Accuracy Distribution =====
print("5. Prediction Accuracy Distribution")
errors = np.abs(y_test - y_pred)

plt.figure(figsize=(10, 6))
plt.hist(errors, bins=50, color='steelblue', edgecolor='black', alpha=0.7)
plt.axvline(mae, color='red', linestyle='--', linewidth=2, label=f'MAE = {mae:.2f}')
plt.title("Distribution of Prediction Errors (Linear Regression)", fontsize=14, fontweight='bold')
plt.xlabel("Absolute Error (Points)", fontsize=12)
plt.ylabel("Frequency", fontsize=12)
plt.legend(fontsize=11)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('report/figures/error_distribution.png', dpi=300, bbox_inches='tight')
plt.close()

# ===== GRAPH 4: Actual vs Predicted Scatter =====
print("6. Actual vs Predicted Scatter Plot")
plt.figure(figsize=(8, 8))
plt.scatter(y_test, y_pred, alpha=0.3, s=10, color='navy')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', linewidth=2, label='Perfect Prediction')
plt.title("Actual vs Predicted Points (Linear Regression)", fontsize=14, fontweight='bold')
plt.xlabel("Actual Points", fontsize=12)
plt.ylabel("Predicted Points", fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('report/figures/actual_vs_predicted.png', dpi=300, bbox_inches='tight')
plt.close()

# ===== Train Neural Network =====
print("7. Training Neural Network...")

# Custom R² metric
def r2_score_metric(y_true, y_pred):
    ss_res = tf.reduce_sum(tf.square(y_true - y_pred))
    ss_tot = tf.reduce_sum(tf.square(y_true - tf.reduce_mean(y_true)))
    return 1 - ss_res / (ss_tot + tf.keras.backend.epsilon())

# Build model
nn_model = keras.Sequential([
    keras.layers.Input(shape=(X_train_scaled.shape[1],)),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(1)
])

nn_model.compile(
    optimizer='adam',
    loss='mse',
    metrics=[r2_score_metric]
)

# Train
history = nn_model.fit(
    X_train_scaled, y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=25,
    verbose=0
)

# ===== GRAPH 5: Training History =====
print("8. Neural Network Training History")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Loss plot
ax1.plot(history.history['loss'], label='Training Loss', linewidth=2)
ax1.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
ax1.set_title('Model Loss During Training', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Loss (MSE)', fontsize=12)
ax1.legend(fontsize=11)
ax1.grid(True, linestyle='--', alpha=0.6)

# R² plot
ax2.plot(history.history['r2_score_metric'], label='Training R²', linewidth=2)
ax2.plot(history.history['val_r2_score_metric'], label='Validation R²', linewidth=2)
ax2.set_title('Model R² Score During Training', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('R² Score', fontsize=12)
ax2.legend(fontsize=11)
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig('report/figures/nn_training_history.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nAll graphs saved successfully to report/figures/")
print("Generated files:")
print("  - avg_points_by_position.png")
print("  - top5_form_evolution.png")
print("  - error_distribution.png")
print("  - actual_vs_predicted.png")
print("  - nn_training_history.png")
