# Fantasy Premier League Points Predictor

This project aims to predict the points scored by players in the Fantasy Premier League (FPL). We leverage historical data to build models that can forecast player performance.

## Dataset

We utilized the Fantasy Premier League dataset spanning from the 2016-2017 season up until the 2022-2023 season.

## Data Preprocessing

### Data Cleaning
To ensure data quality and relevance, we performed rigorous data cleaning. We removed the two earliest seasons from the dataset. This decision was made due to a significant three-year time gap between those seasons and the most recent three seasons, as well as the presence of numerous null values across several features in the older data.

### Feature Engineering
We enriched the dataset by engineering new features to better capture game dynamics and player performance:
- **Team Goals:** A feature determining how many goals the player's team scored in a match.
- **Home/Away:** A categorical feature indicating whether the player's team was playing at home or away.
- **Player Form:** A calculated score representing a player's recent form, based on their performance in the last 5 games played.

## Methodology

We experimented with two primary modeling approaches:
1.  **Linear Regression**
2.  **Neural Network Architecture**

### Results
The Neural Network architecture demonstrated superior performance compared to the Linear Regression model.
- **Mean Absolute Error (MAE):** 1.14 points

## Explainable AI (XAI)

To understand the decision-making process of our models and ensure transparency, we employed Explainable AI techniques:
- **SHAP (SHapley Additive exPlanations)**
- **LIME (Local Interpretable Model-agnostic Explanations)**

These tools helped us interpret feature importance and model predictions.
