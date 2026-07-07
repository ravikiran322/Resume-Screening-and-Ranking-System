import os
import re
import logging
from typing import List, Set
import nltk

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("ResumeScreening")

# Predefined skill set for fallback keyword matching (grouped for clarity)
DEFAULT_SKILLS = {
    # Programming Languages
    "python", "java", "c++", "c#", "javascript", "typescript", "ruby", "go", "golang", "rust", "php", "swift", "kotlin", "sql", "r", "scala", "shell scripting", "bash", "powershell",
    # AI/ML/Data Science
    "machine learning", "deep learning", "nlp", "natural language processing", "computer vision", "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn", "pandas", "numpy", "matplotlib", "seaborn", "scipy", "xgboost", "lightgbm", "spacy", "nltk", "huggingface", "transformers", "llm", "large language models", "data science", "data analysis", "statistics", "neural networks", "reinforcement learning",
    # Web Development
    "html", "css", "react", "angular", "vue", "django", "flask", "fastapi", "node.js", "nodejs", "express.js", "spring boot", "asp.net", "laravel", "bootstrap", "tailwind", "jquery", "graphql", "rest api",
    # Cloud & DevOps
    "aws", "amazon web services", "azure", "gcp", "google cloud", "docker", "kubernetes", "jenkins", "git", "github", "gitlab", "ci/cd", "terraform", "ansible", "linux", "unix", "cloud computing",
    # Databases & Big Data
    "mysql", "postgresql", "mongodb", "redis", "sqlite", "oracle", "cassandra", "elasticsearch", "spark", "hadoop", "hive", "kafka", "snowflake", "bigquery", "data engineering",
    # Software Engineering & Methodologies
    "agile", "scrum", "jira", "confluence", "sdlc", "oop", "object-oriented programming", "system design", "microservices", "api design", "test-driven development", "tdd", "unit testing",
    # Other domains & Soft Skills
    "project management", "product management", "leadership", "communication", "problem solving", "teamwork", "analytics", "business analysis", "tableau", "power bi", "excel", "data visualization"
}

def ensure_directories() -> None:
    """Ensures that the required directories for the application exist."""
    directories = [
        "data",
        "data/resumes",
        "output",
        "models"
    ]
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created directory: {directory}")

def download_nltk_resource(resource_name: str) -> None:
    """Downloads an NLTK resource if it is not already available."""
    try:
        nltk.data.find(resource_name)
    except LookupError:
        logger.info(f"Downloading NLTK resource: {resource_name}...")
        try:
            # For resources like 'tokenizers/punkt', download just 'punkt'
            download_name = resource_name.split('/')[-1] if '/' in resource_name else resource_name
            nltk.download(download_name, quiet=True)
            logger.info(f"Successfully downloaded NLTK resource: {resource_name}")
        except Exception as e:
            logger.warning(f"Failed to download NLTK resource {resource_name}: {e}. Simple fallback regex tokenization will be used if needed.")

def ensure_nltk_resources() -> None:
    """Ensures that crucial NLTK resources are available locally."""
    resources = [
        "tokenizers/punkt",
        "corpora/stopwords",
        "taggers/averaged_perceptron_tagger"
    ]
    for res in resources:
        download_nltk_resource(res)

def clean_text(text: str) -> str:
    """
    Cleans raw text by:
    - Normalizing whitespace (newlines, tabs, spaces)
    - Stripping non-printable character representations
    - Converting to lowercase (optional, depending on extraction context, but good for base NLP)
    """
    if not text:
        return ""
    # Normalize whitespaces
    text = re.sub(r'\s+', ' ', text)
    # Remove control/non-printable characters (except basic ASCII and common Latin symbols)
    text = re.sub(r'[^\x20-\x7E\n\t]', '', text)
    return text.strip()

def tokenize_text(text: str) -> List[str]:
    """Tokenizes text using NLTK word_tokenize with a fallback to regex split if NLTK fails."""
    try:
        from nltk.tokenize import word_tokenize
        return word_tokenize(text)
    except Exception:
        # Fallback to simple alphanumeric tokenization
        return re.findall(r'\b\w+\b', text)

def get_stopwords() -> Set[str]:
    """Returns a set of English stopwords, fallback to basic list if NLTK is not available."""
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        return {
            "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
            "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
            "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
            "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
            "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
            "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
            "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
            "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
            "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", "here", 
            "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", "more", 
            "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so", 
            "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
        }
