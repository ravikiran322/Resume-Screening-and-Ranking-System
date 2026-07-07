import os
from typing import Dict, List, Any, Tuple
import joblib
import numpy as np
from src.utils import logger

# Path to the serialized ML model
MODEL_PATH = os.path.join("models", "ranking_model.pkl")

# Names of the features used by the ML model
FEATURE_NAMES = [
    "overall_similarity",
    "skill_match_pct",
    "experience_years",
    "experience_match",
    "education_score",
    "education_match"
]

def load_ml_model() -> Any:
    """
    Attempts to load the serialized RandomForestRegressor model from models/ranking_model.pkl.
    Returns None if the file is not found or fails to load.
    """
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            logger.info("Loaded machine learning ranking model from models/ranking_model.pkl.")
            return model
        except Exception as e:
            logger.warning(f"Failed to load ML model from {MODEL_PATH}: {e}. Fallback scorer will be used.")
    else:
        logger.info(f"Model file {MODEL_PATH} not found. Fallback scoring rules will be applied.")
    return None

def heuristic_fit_score(metrics: Dict[str, float], candidate_features: Dict[str, Any]) -> float:
    """
    Alternative scoring model using weighted heuristics if the ML model is not available.
    Returns a score between 0 and 100.
    Weights:
    - Skill Match Percentage: 40%
    - Similarity Score: 30%
    - Experience Match: 20%
    - Education Match: 10%
    """
    skill_score = metrics.get("skill_match_pct", 0.0)  # already 0-100
    sim_score = metrics.get("overall_similarity", 0.0) * 100.0  # scale to 0-100
    exp_score = metrics.get("experience_match", 0.0) * 100.0  # scale to 0-100
    edu_score = metrics.get("education_match", 0.0) * 100.0  # scale to 0-100
    
    score = (0.40 * skill_score) + (0.30 * sim_score) + (0.20 * exp_score) + (0.10 * edu_score)
    return float(np.clip(score, 0.0, 100.0))

def score_candidate(
    candidate_features: Dict[str, Any],
    metrics: Dict[str, float],
    model: Any = None
) -> Tuple[float, str]:
    """
    Computes the final candidate score (0-100) using either the loaded ML model or the heuristic fallback.
    Also returns a detailed natural language explanation (Ranking Reason) for the score.
    """
    # 1. Prepare Feature Vector for ML Model
    # Features must match the exact ordering of training features
    feature_vector = [
        metrics.get("overall_similarity", 0.0),
        metrics.get("skill_match_pct", 0.0),
        candidate_features.get("experience_years", 0.0),
        metrics.get("experience_match", 0.0),
        candidate_features.get("education_score", 0.0),
        metrics.get("education_match", 0.0)
    ]
    
    # 2. Compute Score
    is_ml_used = False
    if model is not None:
        try:
            # Reshape feature vector to 2D array for scikit-learn
            x_input = np.array(feature_vector).reshape(1, -1)
            # RandomForest prediction
            pred = model.predict(x_input)[0]
            # RandomForest fit scores are trained to output 0-100
            final_score = float(np.clip(pred, 0.0, 100.0))
            is_ml_used = True
        except Exception as e:
            logger.error(f"Error during ML model prediction: {e}. Falling back to heuristics.")
            final_score = heuristic_fit_score(metrics, candidate_features)
    else:
        final_score = heuristic_fit_score(metrics, candidate_features)
        
    # Round final score to 2 decimal places
    final_score = round(final_score, 2)
    
    # 3. Generate Ranking Reason
    # Count skills
    cand_skills = candidate_features.get("skills", [])
    jd_skills = metrics.get("matching_skills_count", 0.0) # wait, we can pass matched count or calculate it
    # We want format: "Matched X/Y required skills, Z years experience, [Degree details]"
    # Let's count matching skills: we need total required skills.
    # To get total required skills, we know skill_match_pct and matching_skills_count.
    # matching_skills_count = cand_skills intersect jd_skills
    # Let's write a robust reason formatter.
    matching_count = int(metrics.get("matching_skills_count", 0))
    # Approximate total required skills from percentage
    pct = metrics.get("skill_match_pct", 0.0)
    if pct > 0:
        total_req_skills = round((matching_count / pct) * 100)
    else:
        total_req_skills = 0
        
    skill_text = f"Matched {matching_count} skill(s)"
    if total_req_skills > 0:
        skill_text = f"Matched {matching_count}/{total_req_skills} required skills"
        
    exp_years = candidate_features.get("experience_years", 0.0)
    exp_text = f"{exp_years} year(s) of experience" if exp_years != 1.0 else "1 year of experience"
    
    edu_raw = candidate_features.get("education_raw", "Not Specified")
    edu_level = candidate_features.get("education_level", "Not Specified")
    edu_text = f"{edu_level} degree"
    if edu_raw and edu_raw != edu_level:
        # Truncate raw degree description if too long
        clean_raw = edu_raw if len(edu_raw) < 40 else edu_raw[:37] + "..."
        edu_text = f"{clean_raw}"
        
    model_tag = "[ML Model]" if is_ml_used else "[Heuristic Model]"
    reason = f"{model_tag} {skill_text} ({round(pct, 1)}% match), {exp_text}, holding {edu_text}."
    
    return final_score, reason
