import re
import os
from typing import Dict, List, Set, Any, Tuple
import nltk
from src.utils import logger, DEFAULT_SKILLS, tokenize_text, get_stopwords

def extract_name(text: str, file_path: str) -> str:
    """
    Extracts the candidate's name from resume text.
    Uses NLTK Named Entity Recognition (NER) on the first portion of the resume,
    falling back to line-based heuristics and then filename analysis.
    """
    # Clean up filename for fallback
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    fallback_name = base_name.replace("_", " ").replace("-", " ").title()
    # Remove common words from filename fallback if they exist
    fallback_name = re.sub(r'\b(Resume|CV|Curriculum|Vitae|Format|Profile)\b', '', fallback_name, flags=re.IGNORECASE).strip()
    if not fallback_name:
        fallback_name = "Candidate"

    # Option 1: Try NLTK NER on the first 1000 characters (typically where the header / name is)
    try:
        header_text = text[:1000]
        sentences = nltk.sent_tokenize(header_text)
        for sentence in sentences:
            tokens = nltk.word_tokenize(sentence)
            tagged = nltk.pos_tag(tokens)
            chunks = nltk.ne_chunk(tagged)
            
            # Look for PERSON chunks
            for chunk in chunks:
                if hasattr(chunk, 'label') and chunk.label() == 'PERSON':
                    # Extract the name as a string
                    name = " ".join([c[0] for c in chunk.leaves()])
                    # Validate the name (must be 2-3 words, no numbers, common header terms)
                    words = name.split()
                    if 1 < len(words) <= 3 and not any(char.isdigit() for char in name):
                        # Filter out common header words
                        ignore_words = {"resume", "cv", "curriculum", "vitae", "summary", "experience", "education", "skills", "contact", "email", "phone"}
                        if not any(w.lower() in ignore_words for w in words):
                            logger.info(f"NLTK NER extracted name: {name}")
                            return name
    except Exception as e:
        logger.debug(f"NLTK NER name extraction failed: {e}. Falling back to heuristics.")

    # Option 2: Heuristics based on the first few non-empty lines
    # Resumes often start with Name, then contact info.
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    ignore_lines_keywords = {"resume", "cv", "curriculum", "vitae", "profile", "contact", "summary", "about me"}
    
    for line in lines[:4]:
        # Clean line from extra whitespaces
        clean_line = re.sub(r'\s+', ' ', line).strip()
        # Candidate names usually are 2 to 4 words
        words = clean_line.split()
        if 2 <= len(words) <= 4:
            # Check for no numbers, no emails, no phone numbers, and not containing header words
            if not any(char.isdigit() for char in clean_line) and "@" not in clean_line and ":" not in clean_line:
                if not any(w.lower() in ignore_lines_keywords for w in words):
                    # Check capitalization: names are usually capitalized
                    if all(w[0].isupper() for w in words if w.isalpha()):
                        logger.info(f"Heuristics extracted name: {clean_line}")
                        return clean_line

    # Option 3: Fallback to cleaned filename
    logger.info(f"Name extraction falling back to filename: {fallback_name}")
    return fallback_name

def extract_skills(text: str, skill_set: Set[str] = DEFAULT_SKILLS) -> List[str]:
    """
    Extracts skills by matching terms against a set of predefined skills.
    Uses regex with word boundaries to avoid false positives (e.g., 'Go' in 'Good').
    """
    matched_skills = []
    text_lower = text.lower()
    
    # Process multi-word skills first to ensure they aren't parsed as separate single words
    sorted_skills = sorted(list(skill_set), key=len, reverse=True)
    
    for skill in sorted_skills:
        # Create regex with word boundaries
        # For skills containing special characters (like C++, C#, .NET), handle regex escaping
        skill_escaped = re.escape(skill)
        
        # Adjust boundaries for special characters (e.g. C++ doesn't end with a word char)
        if skill.endswith('+') or skill.endswith('#') or skill.startswith('.'):
            # Use negative lookbehind/lookahead for word chars or specific punctuation
            pattern = rf'(?<!\w){skill_escaped}(?!\w)'
        else:
            pattern = rf'\b{skill_escaped}\b'
            
        if re.search(pattern, text_lower):
            matched_skills.append(skill)
            # Remove matched skill from text to avoid sub-string matching if overlapping
            text_lower = re.sub(pattern, " ", text_lower)
            
    # Sort alphabetically for consistency
    return sorted(matched_skills)

def extract_education(text: str) -> Dict[str, Any]:
    """
    Extracts the highest education level and degree details.
    Maps degrees to numeric scores for ML scoring.
    """
    # Define degree levels and hierarchy (higher number = higher qualification)
    degree_hierarchy = [
        {"level": "PhD", "score": 5, "patterns": [r'\bph\.?d\b', r'\bdoctorate\b', r'\bdoctor of philosophy\b']},
        {"level": "Master", "score": 4, "patterns": [r'\bm\.?s\.?\b', r'\bm\.?tech\b', r'\bmsc\b', r'\bmaster\'?s?\s*(?:of|in)?\b', r'\bm\.?b\.?a\b']},
        {"level": "Bachelor", "score": 3, "patterns": [r'\bb\.?s\.?\b', r'\bb\.?tech\b', r'\bbsc\b', r'\bbachelor\'?s?\s*(?:of|in)?\b', r'\bb\.?a\b', r'\bb\.?b\.?a\b']},
        {"level": "Associate/Diploma", "score": 2, "patterns": [r'\bdiploma\b', r'\bassociate\'?s?\s*(?:degree)?\b']},
        {"level": "High School", "score": 1, "patterns": [r'\bhigh\s*school\b', r'\bsecondary\s*education\b']}
    ]
    
    text_lower = text.lower()
    highest_score = 0
    highest_level = "Not Specified"
    extracted_degree = ""
    
    # Check degree levels sequentially
    for deg in degree_hierarchy:
        for pattern in deg["patterns"]:
            match = re.search(pattern, text_lower)
            if match:
                # Found a degree. Record it if it is the highest so far.
                if deg["score"] > highest_score:
                    highest_score = deg["score"]
                    highest_level = deg["level"]
                    # Extract a snippet around the match to get context (e.g. "Bachelor of Science in CS")
                    start = max(0, match.start() - 10)
                    end = min(len(text), match.end() + 50)
                    snippet = text[start:end].strip()
                    # Clean up the snippet to get a readable degree line
                    snippet_lines = snippet.split("\n")
                    extracted_degree = snippet_lines[0] if snippet_lines else snippet
                    
    # Clean up the extracted degree string
    extracted_degree = re.sub(r'\s+', ' ', extracted_degree).strip()
    
    return {
        "education_level": highest_level,
        "education_score": highest_score,
        "raw_degree": extracted_degree if extracted_degree else highest_level
    }

def extract_experience(text: str) -> float:
    """
    Extracts years of professional experience from the resume text using regex.
    Returns a float representing years. Defaults to 0.0 if not found.
    """
    text_lower = text.lower()
    
    # Regex patterns to capture years of experience
    # Example: "5+ years of experience", "10 years experience", "experience: 3 years"
    patterns = [
        # X+ years of experience / X years of experience
        r'\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:year|yr)s?\s*(?:of\s*)?(?:professional\s*|work\s*)?experience\b',
        # X years in / X years working
        r'\b(\d{1,2}(?:\.\d)?)\s*(?:year|yr)s?\s*(?:in|working|field|industry)\b',
        # Experience: X years
        r'\bexperience\s*(?::|-)?\s*(\d{1,2}(?:\.\d)?)\s*(?:year|yr)s?\b',
        # X+ years total
        r'\b(\d{1,2}(?:\.\d)?)\s*\+?\s*(?:year|yr)s?\s*total\b'
    ]
    
    years = []
    for pattern in patterns:
        matches = re.findall(pattern, text_lower)
        for match in matches:
            try:
                years.append(float(match))
            except ValueError:
                continue
                
    if years:
        # Return the maximum found experience to be optimistic, but cap at 40 years to avoid anomalies
        val = max(years)
        return min(val, 40.0)
        
    # Option 2: Fallback to summing up date ranges (e.g. 2018 - 2022, Jan 2015 to Dec 2017)
    # Let's check for year ranges like "2018 - 2022" or "2018-2020" or "2015 to 2019"
    # To keep it simple but accurate:
    date_ranges = re.findall(r'\b(19\d{2}|20\d{2})\s*(?:-|–|to)\s*(20\d{2}|present)\b', text_lower)
    total_exp = 0.0
    import datetime
    current_year = datetime.datetime.now().year
    
    for start, end in date_ranges:
        try:
            start_yr = int(start)
            end_yr = current_year if end == "present" else int(end)
            diff = end_yr - start_yr
            if 0 < diff <= 15: # Filter out unrealistic durations for a single job
                total_exp += diff
        except ValueError:
            continue
            
    if total_exp > 0:
        logger.info(f"Extracted experience by summing date ranges: {total_exp} years")
        return min(total_exp, 40.0)
        
    return 0.0

def extract_features(text: str, file_path: str) -> Dict[str, Any]:
    """
    Extracts all candidate features from resume text.
    """
    name = extract_name(text, file_path)
    skills = extract_skills(text)
    education_info = extract_education(text)
    experience_years = extract_experience(text)
    
    return {
        "candidate_name": name,
        "skills": skills,
        "education_level": education_info["education_level"],
        "education_score": education_info["education_score"],
        "education_raw": education_info["raw_degree"],
        "experience_years": experience_years
    }
