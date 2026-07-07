import os
import glob
import json
import pandas as pd
from typing import List, Dict, Any

from src.utils import logger, ensure_directories, ensure_nltk_resources
from src.parser import parse_resume
from src.feature_extractor import extract_features
from src.similarity import calculate_similarity_metrics
from src.ranking_model import load_ml_model, score_candidate

def initialize_system() -> None:
    """
    Initializes system requirements: folders, NLTK packages, sample data, and models.
    """
    logger.info("Initializing system...")
    ensure_directories()
    ensure_nltk_resources()
    
    # 1. Check if job description and resumes exist. If not, generate them!
    jd_path = os.path.join("data", "job_description.txt")
    resumes_dir = os.path.join("data", "resumes")
    
    has_resumes = os.path.exists(resumes_dir) and len(glob.glob(os.path.join(resumes_dir, "*"))) >= 10
    
    if not os.path.exists(jd_path) or not has_resumes:
        logger.info("Sample resumes or job description not found. Running seed script...")
        from generate_data import setup_test_data
        setup_test_data()
        
    # 2. Check if ML model exists. If not, train it!
    model_path = os.path.join("models", "ranking_model.pkl")
    if not os.path.exists(model_path):
        logger.info("Trained model not found at models/ranking_model.pkl. Auto-training model...")
        from train_model import train_ranking_model
        train_ranking_model()

def print_ascii_table(df: pd.DataFrame) -> None:
    """Prints a beautiful ASCII table of ranked candidates to the console."""
    print("\n" + "=" * 105)
    print(f"| {'Rank':<4} | {'Candidate Name':<20} | {'Score (0-100)':<13} | {'Similarity':<10} | {'Experience':<11} | {'Education':<12} |")
    print("-" * 105)
    
    for idx, row in df.iterrows():
        rank = idx + 1
        name = row['Candidate Name']
        # Truncate long names for console printing
        name_print = name[:18] + ".." if len(name) > 20 else name
        score = f"{row['Final Score']:.2f}"
        sim = f"{row['Similarity Score']:.2f}"
        exp = f"{row['Experience']}"
        edu = f"{row['Education']}"
        
        print(f"| {rank:<4} | {name_print:<20} | {score:<13} | {sim:<10} | {exp:<11} | {edu:<12} |")
        
    print("=" * 105 + "\n")

def main() -> None:
    # Initialize all resources and models
    initialize_system()
    
    # Load the job description
    jd_path = os.path.join("data", "job_description.txt")
    try:
        with open(jd_path, "r", encoding="utf-8") as f:
            job_desc_text = f.read()
        logger.info("Loaded Job Description successfully.")
    except Exception as e:
        logger.error(f"Failed to read Job Description from {jd_path}: {e}")
        return
        
    # Extract features from job description (reference)
    # The Job Description name can be represented as "Job Description"
    jd_features = extract_features(job_desc_text, jd_path)
    logger.info(f"Extracted Job Description features. Required Skills identified: {jd_features['skills']}")
    
    # Load ML Ranking Model
    model = load_ml_model()
    
    # Find all resumes
    resumes_dir = os.path.join("data", "resumes")
    # Support PDF, DOCX, TXT extensions (case-insensitive)
    resume_patterns = [
        os.path.join(resumes_dir, "*.pdf"),
        os.path.join(resumes_dir, "*.docx"),
        os.path.join(resumes_dir, "*.txt"),
        os.path.join(resumes_dir, "*.md")
    ]
    
    resume_paths: List[str] = []
    for pattern in resume_patterns:
        resume_paths.extend(glob.glob(pattern))
        
    if not resume_paths:
        logger.error(f"No resume files found in {resumes_dir}.")
        return
        
    logger.info(f"Found {len(resume_paths)} resume files to process.")
    
    candidate_records: List[Dict[str, Any]] = []
    
    # Process each resume
    for idx, path in enumerate(resume_paths, start=1):
        filename = os.path.basename(path)
        logger.info(f"[{idx}/{len(resume_paths)}] Processing resume: {filename}")
        
        try:
            # 1. Parse raw text
            raw_text = parse_resume(path)
            
            # 2. Extract features
            cand_features = extract_features(raw_text, path)
            
            # 3. Calculate similarity metrics against JD
            metrics = calculate_similarity_metrics(raw_text, cand_features, job_desc_text, jd_features)
            
            # 4. Generate fit score and ranking reason
            final_score, reason = score_candidate(cand_features, metrics, model)
            
            # 5. Append candidate record
            candidate_records.append({
                "Candidate Name": cand_features["candidate_name"],
                "Final Score": final_score,
                "Similarity Score": metrics["overall_similarity"],
                "Matching Skills": ", ".join(sorted(list(set(cand_features["skills"]).intersection(set(jd_features["skills"]))))),
                "Experience": f"{cand_features['experience_years']} years",
                "Education": cand_features["education_level"],
                "Ranking Reason": reason,
                # Keep these additional details in the exports for thoroughness
                "Total Skills Extracted": len(cand_features["skills"]),
                "TF-IDF Similarity": metrics["tfidf_similarity"],
                "Semantic Similarity": metrics["semantic_similarity"],
                "Skill Match Pct": metrics["skill_match_pct"],
                "Degree Raw": cand_features["education_raw"]
            })
            
        except Exception as e:
            logger.error(f"Failed to process resume {filename}: {e}. Skipping candidate.")
            continue
            
    if not candidate_records:
        logger.error("No candidates were successfully processed.")
        return
        
    # Sort candidates by Final Score descending, then by Similarity Score descending as a tie-breaker
    candidate_df = pd.DataFrame(candidate_records)
    candidate_df.sort_values(by=["Final Score", "Similarity Score"], ascending=[False, False], inplace=True)
    candidate_df.reset_index(drop=True, inplace=True)
    
    # Display the results in the console
    logger.info("Ranking Completed. Final Candidate Standings:")
    print_ascii_table(candidate_df)
    
    # Ensure output directory exists
    os.makedirs("output", exist_ok=True)
    
    # Export to CSV
    csv_path = os.path.join("output", "ranked_candidates.csv")
    candidate_df.to_csv(csv_path, index=False)
    logger.info(f"Exported ranked candidates to CSV: {csv_path}")
    
    # Export to JSON
    json_path = os.path.join("output", "ranked_candidates.json")
    # Convert dataframe to list of dicts for clean formatting
    json_records = candidate_df.to_dict(orient="records")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_records, f, indent=4, ensure_ascii=False)
    logger.info(f"Exported ranked candidates to JSON: {json_path}")
    
    logger.info("System execution completed successfully!")

if __name__ == "__main__":
    main()
