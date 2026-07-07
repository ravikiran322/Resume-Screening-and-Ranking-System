from typing import Dict, List, Set, Any, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.utils import logger, clean_text, get_stopwords
from src.feature_extractor import extract_skills, extract_education, extract_experience

# Attempt to load SentenceTransformers for advanced semantic similarity
HAS_SENTENCE_TRANSFORMERS = False
ST_MODEL = None

try:
    from sentence_transformers import SentenceTransformer
    # We will load the model lazily when needed to avoid slowing imports or failing prematurely
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    logger.info("sentence-transformers not installed. The system will fall back to TF-IDF similarity.")

def get_sentence_transformer_model():
    """Lazily loads the SentenceTransformer model to save memory and handle import issues."""
    global ST_MODEL
    if HAS_SENTENCE_TRANSFORMERS and ST_MODEL is None:
        try:
            logger.info("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
            # Using a very small, fast, and high-quality model
            ST_MODEL = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("SentenceTransformer model loaded successfully.")
        except Exception as e:
            logger.warning(f"Failed to load SentenceTransformer model: {e}. Falling back to TF-IDF.")
            ST_MODEL = None
    return ST_MODEL

def compute_tfidf_similarity(text1: str, text2: str) -> float:
    """
    Computes TF-IDF Cosine Similarity between two text documents.
    """
    if not text1.strip() or not text2.strip():
        return 0.0
        
    try:
        stopwords_list = list(get_stopwords())
        vectorizer = TfidfVectorizer(stop_words=stopwords_list)
        tfidf = vectorizer.fit_transform([text1, text2])
        sim = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
        return float(sim)
    except Exception as e:
        logger.error(f"Error computing TF-IDF similarity: {e}")
        return 0.0

def compute_semantic_similarity(text1: str, text2: str) -> float:
    """
    Computes SentenceTransformer embedding cosine similarity.
    Falls back to TF-IDF if SentenceTransformers is not installed/loaded.
    """
    model = get_sentence_transformer_model()
    if model is None:
        return compute_tfidf_similarity(text1, text2)
        
    try:
        embeddings = model.encode([text1, text2])
        # Reshape for sklearn cosine_similarity
        emb1 = embeddings[0].reshape(1, -1)
        emb2 = embeddings[1].reshape(1, -1)
        sim = cosine_similarity(emb1, emb2)[0][0]
        return float(sim)
    except Exception as e:
        logger.warning(f"Error computing semantic similarity: {e}. Falling back to TF-IDF.")
        return compute_tfidf_similarity(text1, text2)

def calculate_similarity_metrics(
    candidate_text: str,
    candidate_features: Dict[str, Any],
    job_desc_text: str,
    job_desc_features: Dict[str, Any]
) -> Dict[str, float]:
    """
    Compares candidate text/features with job description text/features.
    Generates:
    - tfidf_similarity: float [0, 1]
    - semantic_similarity: float [0, 1] (optional / fallback)
    - skill_match_pct: float [0, 100]
    - education_match: float [0, 1]
    - experience_match: float [0, 1]
    """
    # 1. Text Similarities
    tfidf_sim = compute_tfidf_similarity(candidate_text, job_desc_text)
    semantic_sim = compute_semantic_similarity(candidate_text, job_desc_text)
    
    # 2. Skill Match Percentage
    candidate_skills = set(candidate_features.get("skills", []))
    jd_skills = set(job_desc_features.get("skills", []))
    
    matching_skills = candidate_skills.intersection(jd_skills)
    
    if jd_skills:
        skill_match_pct = (len(matching_skills) / len(jd_skills)) * 100.0
    else:
        # If JD has no skills, default to a high match or 100 if candidate has skills, else 0
        skill_match_pct = 100.0 if not jd_skills and candidate_skills else 0.0
        
    # 3. Education Match Score
    # Map candidate vs JD education levels
    cand_edu_score = candidate_features.get("education_score", 0)
    jd_edu_score = job_desc_features.get("education_score", 0)
    
    if jd_edu_score > 0:
        # Candidate score divided by JD score (capped at 1.0)
        # E.g., if JD requires Bachelor's (3) and candidate has Master's (4), score is 1.0.
        # If JD requires Master's (4) and candidate has Bachelor's (3), score is 0.75.
        edu_match = min(1.0, cand_edu_score / jd_edu_score)
    else:
        # If JD doesn't specify education, candidate gets 1.0 (pass)
        edu_match = 1.0
        
    # 4. Experience Match Score
    cand_exp = candidate_features.get("experience_years", 0.0)
    jd_exp = job_desc_features.get("experience_years", 0.0)
    
    if jd_exp > 0.0:
        # Candidate years divided by JD years (capped at 1.0)
        # E.g., if JD requires 5 years and candidate has 3, score is 0.6.
        # If candidate has 7, score is 1.0.
        exp_match = min(1.0, cand_exp / jd_exp)
    else:
        # If JD doesn't specify experience, candidate gets 1.0 (pass)
        exp_match = 1.0
        
    # Calculate an overall text similarity (average of tfidf and semantic)
    overall_similarity = (tfidf_sim + semantic_sim) / 2.0
        
    return {
        "tfidf_similarity": tfidf_sim,
        "semantic_similarity": semantic_sim,
        "overall_similarity": overall_similarity,
        "skill_match_pct": skill_match_pct,
        "education_match": edu_match,
        "experience_match": exp_match,
        "matching_skills_count": float(len(matching_skills))
    }
