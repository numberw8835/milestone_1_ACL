# ============================================================
# 📊 COMPREHENSIVE MODEL PERFORMANCE REPORT
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

def generate_model_report(model, X_train, X_test, y_train, y_test, features, 
                          y_pred_lr=None, y_pred_nn=None, nn_model=None):
    """
    Generates a comprehensive model performance report with visualizations.
    
    Parameters:
    - model: Trained Linear Regression model
    - X_train, X_test: Training and test features
    - y_train, y_test: Training and test targets
    - features: List of feature names
    - y_pred_lr: Linear Regression predictions (optional)
    - y_pred_nn: Neural Network predictions (optional)
    - nn_model: Trained Neural Network model (optional)
    """
    
    print("="*80)
    print("📊 FANTASY PREMIER LEAGUE PREDICTION MODEL - PERFORMANCE REPORT")
    print("="*80)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n")
    
    # ============================================================
    # SECTION 1: Dataset Overview
    # ============================================================
    print("="*80)
    print("📁 SECTION 1: DATASET OVERVIEW")
    print("="*80)
    print(f"Training samples: {len(X_train):,}")
    print(f"Test samples: {len(X_test):,}")
    print(f"Total features: {len(features)}")
    print(f"Target variable: Upcoming gameweek points")
    print(f"\nTarget distribution:")
    print(f"  Mean: {y_train.mean():.2f} points")
    print(f"  Median: {y_train.median():.2f} points")
    print(f"  Std Dev: {y_train.std():.2f} points")
    print(f"  Min: {y_train.min():.2f} points")
    print(f"  Max: {y_train.max():.2f} points")
    
    # ============================================================
    # SECTION 2: Feature Importance Analysis
    # ============================================================
    print("\n" + "="*80)
    print("🔍 SECTION 2: FEATURE IMPORTANCE ANALYSIS")
    print("="*80)
    
    # Calculate feature importance
    feature_importance = pd.DataFrame({
        'Feature': features,
        'Coefficient': model.coef_,
        'Abs_Coefficient': np.abs(model.coef_)
    }).sort_values('Abs_Coefficient', ascending=False)
    
    print("\n🏆 Top 15 Most Important Features:")
    print("-" * 80)
    for idx, row in feature_importance.head(15).iterrows():
        impact = "↑ Positive" if row['Coefficient'] > 0 else "↓ Negative"
        print(f"{row['Feature']:40s} {row['Coefficient']:10.6f} ({impact})")
    
    # Visualize feature importance
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Top 15 features
    top_features = feature_importance.head(15)
    axes[0].barh(range(len(top_features)), top_features['Abs_Coefficient'], color='steelblue')
    axes[0].set_yticks(range(len(top_features)))
    axes[0].set_yticklabels(top_features['Feature'], fontsize=9)
    axes[0].set_xlabel('Absolute Coefficient Value')
    axes[0].set_title('Top 15 Most Important Features')
    axes[0].invert_yaxis()
    axes[0].grid(axis='x', alpha=0.3)
    
    # Positive vs Negative impact
    positive_impact = feature_importance[feature_importance['Coefficient'] > 0].head(10)
    negative_impact = feature_importance[feature_importance['Coefficient'] < 0].head(10)
    
    axes[1].barh(range(len(positive_impact)), positive_impact['Coefficient'], 
                 color='green', alpha=0.7, label='Positive Impact')
    axes[1].barh(range(len(positive_impact), len(positive_impact) + len(negative_impact)), 
                 negative_impact['Coefficient'], color='red', alpha=0.7, label='Negative Impact')
    axes[1].set_yticks(range(len(positive_impact) + len(negative_impact)))
    axes[1].set_yticklabels(list(positive_impact['Feature']) + list(negative_impact['Feature']), fontsize=9)
    axes[1].set_xlabel('Coefficient Value')
    axes[1].set_title('Top 10 Positive vs Negative Impact Features')
    axes[1].legend()
    axes[1].invert_yaxis()
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # ============================================================
    # SECTION 3: Model Performance Metrics
    # ============================================================
    print("\n" + "="*80)
    print("📈 SECTION 3: MODEL PERFORMANCE METRICS")
    print("="*80)
    
    # Linear Regression metrics
    if y_pred_lr is None:
        y_pred_lr = model.predict(X_test)
    
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    
    lr_mae = mean_absolute_error(y_test, y_pred_lr)
    lr_mse = mean_squared_error(y_test, y_pred_lr)
    lr_rmse = np.sqrt(lr_mse)
    lr_r2 = r2_score(y_test, y_pred_lr)
    
    print("\n🤖 Linear Regression Model:")
    print("-" * 80)
    print(f"  Mean Absolute Error (MAE):     {lr_mae:.4f} points")
    print(f"  Root Mean Squared Error (RMSE): {lr_rmse:.4f} points")
    print(f"  R² Score:                       {lr_r2:.4f}")
    
    # Error analysis
    errors = y_test - y_pred_lr
    abs_errors = np.abs(errors)
    
    within_1 = (abs_errors <= 1).sum() / len(errors) * 100
    within_2 = (abs_errors <= 2).sum() / len(errors) * 100
    within_3 = (abs_errors <= 3).sum() / len(errors) * 100
    
    print(f"\n  Prediction Accuracy:")
    print(f"    Within ±1 point:  {within_1:.2f}%")
    print(f"    Within ±2 points: {within_2:.2f}%")
    print(f"    Within ±3 points: {within_3:.2f}%")
    
    # Neural Network metrics (if available)
    if y_pred_nn is not None and nn_model is not None:
        nn_mae = mean_absolute_error(y_test, y_pred_nn)
        nn_rmse = np.sqrt(mean_squared_error(y_test, y_pred_nn))
        nn_r2 = r2_score(y_test, y_pred_nn)
        
        print("\n\n🧠 Neural Network Model:")
        print("-" * 80)
        print(f"  Mean Absolute Error (MAE):     {nn_mae:.4f} points")
        print(f"  Root Mean Squared Error (RMSE): {nn_rmse:.4f} points")
        print(f"  R² Score:                       {nn_r2:.4f}")
        
        print(f"\n  Performance Comparison:")
        print(f"    MAE Improvement:  {((lr_mae - nn_mae) / lr_mae * 100):+.2f}%")
        print(f"    R² Improvement:   {((nn_r2 - lr_r2) / lr_r2 * 100):+.2f}%")
    
    # ============================================================
    # SECTION 4: Prediction Quality Visualization
    # ============================================================
    print("\n" + "="*80)
    print("📊 SECTION 4: PREDICTION QUALITY VISUALIZATION")
    print("="*80)
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Actual vs Predicted scatter plot
    axes[0, 0].scatter(y_test, y_pred_lr, alpha=0.5, s=10, color='steelblue')
    axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                    'r--', lw=2, label='Perfect Prediction')
    axes[0, 0].set_xlabel('Actual Points')
    axes[0, 0].set_ylabel('Predicted Points')
    axes[0, 0].set_title('Actual vs Predicted Points (Linear Regression)')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # 2. Residual plot
    residuals = y_test - y_pred_lr
    axes[0, 1].scatter(y_pred_lr, residuals, alpha=0.5, s=10, color='coral')
    axes[0, 1].axhline(y=0, color='black', linestyle='--', lw=2)
    axes[0, 1].set_xlabel('Predicted Points')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].set_title('Residual Plot')
    axes[0, 1].grid(alpha=0.3)
    
    # 3. Error distribution
    axes[1, 0].hist(abs_errors, bins=50, color='green', alpha=0.7, edgecolor='black')
    axes[1, 0].axvline(lr_mae, color='red', linestyle='--', lw=2, label=f'MAE = {lr_mae:.2f}')
    axes[1, 0].set_xlabel('Absolute Error (points)')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Prediction Errors')
    axes[1, 0].legend()
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Cumulative accuracy
    sorted_errors = np.sort(abs_errors)
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors) * 100
    axes[1, 1].plot(sorted_errors, cumulative, color='purple', lw=2)
    axes[1, 1].axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50th Percentile')
    axes[1, 1].axhline(y=90, color='orange', linestyle='--', alpha=0.5, label='90th Percentile')
    axes[1, 1].set_xlabel('Absolute Error (points)')
    axes[1, 1].set_ylabel('Cumulative Percentage (%)')
    axes[1, 1].set_title('Cumulative Error Distribution')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # ============================================================
    # SECTION 5: Key Insights & Recommendations
    # ============================================================
    print("\n" + "="*80)
    print("💡 SECTION 5: KEY INSIGHTS & RECOMMENDATIONS")
    print("="*80)
    
    print("\n✅ Model Strengths:")
    print(f"  • Achieves {within_2:.1f}% accuracy within ±2 points")
    print(f"  • R² score of {lr_r2:.3f} indicates {'good' if lr_r2 > 0.5 else 'moderate'} predictive power")
    print(f"  • Average prediction error of {lr_mae:.2f} points is reasonable for FPL")
    
    print("\n⚠️ Model Limitations:")
    print(f"  • Prediction errors exceed ±3 points in {(100 - within_3):.1f}% of cases")
    print(f"  • Model may struggle with extreme performances (high/low scores)")
    print(f"  • Does not account for real-time factors (injuries, team news, etc.)")
    
    print("\n🎯 Recommended Use Cases:")
    print("  • Pre-season player selection and budget allocation")
    print("  • Identifying consistent performers (low prediction variance)")
    print("  • Differential captain pick analysis")
    print("  • Transfer decision support (expected points comparison)")
    
    print("\n" + "="*80)
    print("📊 END OF REPORT")
    print("="*80)
    
    # Return summary dictionary
    return {
        'lr_mae': lr_mae,
        'lr_rmse': lr_rmse,
        'lr_r2': lr_r2,
        'within_1pt': within_1,
        'within_2pt': within_2,
        'within_3pt': within_3,
        'top_features': feature_importance.head(10)
    }


# ============================================================
# Generate the report
# ============================================================
report_summary = generate_model_report(
    model=model,
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test,
    features=features.tolist(),
    y_pred_lr=y_pred,
    y_pred_nn=y_pred_nn.flatten() if 'y_pred_nn' in locals() else None,
    nn_model=nn_model if 'nn_model' in locals() else None
)