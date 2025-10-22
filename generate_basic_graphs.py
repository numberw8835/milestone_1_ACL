"""
Script to generate basic graphs from the notebook for inclusion in the report
"""
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# Create figures directory
os.makedirs('report/figures', exist_ok=True)

# Load data
print("Loading data...")
df = pd.read_csv("cleaned_merged_seasons.csv")

# Data cleaning
df_interest = df[df['team_x'].notna()].copy()
print(f"Cleaned data: {len(df_interest)} rows")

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
plt.xticks(rotation=0)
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
    plt.plot(group['GW'], group['form'], marker='o', label=name, linewidth=2, markersize=4)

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

# Drop non-numeric columns that aren't needed
cols_to_drop = ['name', 'kickoff_time', 'fixture']
for col in cols_to_drop:
    if col in df_model.columns:
        df_model = df_model.drop(columns=[col])

# One-hot encoding
categorical_cols = ['position', 'season_x', 'team_x', 'opp_team_name']
df_encoded = pd.get_dummies(df_model, columns=categorical_cols, drop_first=True)

# Features and target
feature_cols = [col for col in df_encoded.columns if col != 'upcoming']
X = df_encoded[feature_cols]
y = df_encoded['upcoming']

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

print(f"   MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")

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
# Sample for clearer visualization
sample_size = min(5000, len(y_test))
sample_indices = np.random.choice(len(y_test), sample_size, replace=False)
y_test_sample = y_test.iloc[sample_indices]
y_pred_sample = y_pred[sample_indices]

plt.figure(figsize=(8, 8))
plt.scatter(y_test_sample, y_pred_sample, alpha=0.3, s=10, color='navy')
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

# ===== GRAPH 5: Feature Importance (Top 15) =====
print("7. Feature Importance (Linear Regression Coefficients)")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': np.abs(model.coef_)
}).sort_values('importance', ascending=False).head(15)

plt.figure(figsize=(10, 6))
plt.barh(range(len(feature_importance)), feature_importance['importance'], color='coral', edgecolor='black')
plt.yticks(range(len(feature_importance)), feature_importance['feature'])
plt.xlabel('Absolute Coefficient Value', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Top 15 Most Important Features (Linear Regression)', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(axis='x', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('report/figures/feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

print("\nAll graphs saved successfully to report/figures/")
print("Generated files:")
print("  - avg_points_by_position.png")
print("  - top5_form_evolution.png")
print("  - error_distribution.png")
print("  - actual_vs_predicted.png")
print("  - feature_importance.png")
