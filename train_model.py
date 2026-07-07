import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
from src.utils import logger, ensure_directories

def generate_synthetic_data(num_samples: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Generates synthetic candidate evaluation features and synthetic 'Fit Scores'
    to train the machine learning ranking model.
    """
    np.random.seed(seed)
    
    # 1. Generate features within typical ranges
    # Text similarity (Cosine similarity ranges from 0.0 to 1.0, typical resumes have 0.1 to 0.8)
    overall_similarity = np.random.uniform(0.1, 0.85, size=num_samples)
    
    # Skill match percentage (0 to 100%)
    # Add correlation: higher text similarity tends to have higher skill match
    skill_match_pct = overall_similarity * 100.0 + np.random.normal(0, 10, size=num_samples)
    skill_match_pct = np.clip(skill_match_pct, 0.0, 100.0)
    
    # Experience in years (0 to 15 years)
    experience_years = np.random.exponential(scale=4.0, size=num_samples)
    experience_years = np.clip(experience_years, 0.0, 15.0)
    
    # Experience match ratio (0.0 to 1.0)
    # Correlation: higher experience years usually means higher experience match
    # Say the JD requires 3 to 6 years of experience
    jd_req_exp = np.random.choice([3.0, 4.0, 5.0, 6.0], size=num_samples)
    experience_match = np.minimum(1.0, experience_years / jd_req_exp)
    
    # Education Level Score (1 to 5)
    education_score = np.random.choice([1, 2, 3, 4, 5], p=[0.05, 0.10, 0.50, 0.30, 0.05], size=num_samples)
    
    # Education Match Score (0.0 to 1.0)
    # JD requirements: High School (1), Associate (2), Bachelor (3), Master (4)
    jd_req_edu = np.random.choice([3, 4], p=[0.70, 0.30], size=num_samples)
    education_match = np.minimum(1.0, education_score / jd_req_edu)
    
    # Create DataFrame
    df = pd.DataFrame({
        "overall_similarity": overall_similarity,
        "skill_match_pct": skill_match_pct,
        "experience_years": experience_years,
        "experience_match": experience_match,
        "education_score": education_score.astype(float),
        "education_match": education_match
    })
    
    # 2. Compute synthetic "Fit Score" target label (0 to 100) using a weighted formula + noise
    # Base formula reflecting resume ranking criteria
    # - Skill match: 35% weight
    # - Semantic Similarity: 25% weight
    # - Experience match: 20% weight
    # - Education match: 15% weight
    # - Extra experience bonus: 5% weight
    base_fit = (
        0.35 * df["skill_match_pct"] +
        0.25 * (df["overall_similarity"] * 100.0) +
        0.20 * (df["experience_match"] * 100.0) +
        0.15 * (df["education_match"] * 100.0) +
        0.05 * (df["experience_years"] / 15.0 * 100.0)
    )
    
    # Add random noise to make the ML model learn a generalizable function rather than exact formulas
    noise = np.random.normal(0, 3.0, size=num_samples)
    fit_score = base_fit + noise
    df["fit_score"] = np.clip(fit_score, 0.0, 100.0)
    
    return df

def train_ranking_model() -> None:
    """
    Generates synthetic data, trains a RandomForestRegressor, evaluates it,
    and serializes the model.
    """
    logger.info("Initializing project directories...")
    ensure_directories()
    
    logger.info("Generating synthetic candidate data for training...")
    df = generate_synthetic_data(num_samples=600)
    
    # Define features and target
    X = df[[
        "overall_similarity",
        "skill_match_pct",
        "experience_years",
        "experience_match",
        "education_score",
        "education_match"
    ]]
    y = df["fit_score"]
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    logger.info(f"Training set size: {X_train.shape[0]} | Testing set size: {X_test.shape[0]}")
    
    # Train Random Forest Regressor
    # Keep hyperparams reasonable to avoid overfitting
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=6,
        min_samples_split=5,
        random_state=42
    )
    
    logger.info("Fitting Random Forest Regressor...")
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    logger.info("Model training complete.")
    logger.info(f"Evaluation Metrics on Test Set:")
    logger.info(f"  Mean Squared Error (MSE): {mse:.4f}")
    logger.info(f"  Root Mean Squared Error (RMSE): {rmse:.4f}")
    logger.info(f"  R-squared (R2) Score: {r2:.4f} ({r2*100:.1f}% variance explained)")
    
    # Feature Importances
    importances = model.feature_importances_
    logger.info("Feature Importances:")
    for feat, imp in zip(X.columns, importances):
        logger.info(f"  {feat}: {imp:.4f}")
        
    # Serialize model using joblib
    model_dir = "models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    model_path = os.path.join(model_dir, "ranking_model.pkl")
    joblib.dump(model, model_path)
    logger.info(f"Successfully saved trained model to {model_path}")

if __name__ == "__main__":
    train_ranking_model()
