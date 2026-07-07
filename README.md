# Resume Screening and Ranking System Using NLP and ML

An automated Python-based candidate screening system that parses resumes (PDF, DOCX, TXT), extracts key professional features, computes semantic similarity against a job description, and utilizes a Machine Learning model to rank candidates.

---

## Architecture Overview

The system runs a structured pipeline from raw document ingestion to machine learning ranking:

```mermaid
graph TD
    A[Job Description .txt] -->|Feature Extraction| B[Required Skills & Experience]
    C[Resumes .pdf, .docx, .txt] -->|Parser| D[Raw Extracted Text]
    D -->|Feature Extractor| E[Candidate Features: Name, Skills, Education, Exp]
    B & E -->|NLP Cosine Similarity| F[Similarity Metrics]
    E & F -->|RandomForestRegressor| G[Candidate Fit Score: 0-100]
    G -->|Ranking Engine| H[Ranked Candidates CSV & JSON]
```

### Module Descriptions
- **`main.py`**: The main entry point that orchestrates the initialization, processing, scoring, and exporting steps.
- **`generate_data.py`**: A seeding utility that populates `data/` with a reference job description and 11 distinct resumes (PDF, DOCX, TXT formats) representing various candidate profiles.
- **`train_model.py`**: Generates synthetic candidate records with correlated features to train and serialize the machine learning ranking model.
- **`src/parser.py`**: Handles text extraction from PDF (`pdfplumber`), DOCX (`python-docx`), and TXT documents.
- **`src/feature_extractor.py`**: Employs Regex and NLTK to parse candidate names, match skills, extract education degrees, and determine years of experience.
- **`src/similarity.py`**: Computes text similarities using **TF-IDF + Cosine Similarity** and **SentenceTransformers** (using the `all-MiniLM-L6-v2` model) as an advanced semantic metric.
- **`src/ranking_model.py`**: Loads the serialized RandomForest model (or falls back to a weighted heuristic model if the ML model is missing) to predict final scores and generate natural language ranking reasons.
- **`src/utils.py`**: Manages directory layouts, sets up logging, and downloads required NLTK resources dynamically.

---

## Getting Started

### Prerequisites
- Python 3.11 (Python 3.9+ is supported)
- `pip` package manager

### Installation
1. Clone this repository or open the workspace directory.
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Running the System
The system is designed to run seamlessly out-of-the-box. Running `main.py` will automatically seed the input files and train the ML model if they are not already present:

```bash
python main.py
```

*Note: You can also train the model manually at any time by running `python train_model.py` or regenerate sample candidates by running `python generate_data.py`.*

---

## Machine Learning Model

The ranking engine uses a **Random Forest Regressor** trained on a synthetically generated dataset of candidate feature vectors. 

### Why Random Forest Regressor?
- **Non-Linear Relationships**: Candidate suitability is not purely linear. A candidate with high experience but completely mismatched skills should be scored very low. Tree-based models capture these interactions natively.
- **Feature Importance**: Random Forest allows us to inspect feature weightings, ensuring the model prioritizes critical elements like skill alignment and semantic similarity.
- **Robustness to Noise**: Resumes are notoriously messy; training the model with synthetic noise prevents overfitting to perfect inputs.

### Feature Importances (From Training)
1. **`skill_match_pct`** (~45%): How well the candidate's skills match the job requirements.
2. **`overall_similarity`** (~22%): Semantic and lexical text overlap (TF-IDF and Transformer embeddings).
3. **`experience_match`** (~18%): Candidate's years of experience relative to what the job requires.
4. **`education_match`** (~9%): The candidate's degree level relative to the job's requirements.
5. **`experience_years`** (~4%): Raw experience length.
6. **`education_score`** (~2%): Raw degree level score.

---

## Sample Execution Output

When executing `python main.py`, the system displays the ranked candidates in the console:

```text
=========================================================================================================
| Rank | Candidate Name       | Score (0-100) | Similarity | Experience  | Education    |
---------------------------------------------------------------------------------------------------------
| 1    | Alice Smith          | 77.89         | 0.64       | 5.0 years   | Master       |
| 2    | Ian Malcolm          | 67.89         | 0.50       | 10.0 years  | PhD          |
| 3    | Charlie Brown        | 60.30         | 0.46       | 4.0 years   | PhD          |
| 4    | Fiona Gallagher      | 56.40         | 0.38       | 7.0 years   | Bachelor     |
| 5    | Diana Prince         | 52.26         | 0.36       | 6.0 years   | Bachelor     |
| 6    | Kevin Mitnick        | 49.80         | 0.25       | 12.0 years  | Associate/Diploma |
| 7    | George Costanza      | 43.54         | 0.22       | 8.0 years   | Bachelor     |
| 8    | Bob Jones            | 37.98         | 0.30       | 3.0 years   | Bachelor     |
| 9    | Julia Roberts        | 36.83         | 0.24       | 3.0 years   | Bachelor     |
| 10   | Hannah Abbott        | 36.49         | 0.33       | 1.0 years   | Bachelor     |
| 11   | Evan Wright          | 36.37         | 0.32       | 2.0 years   | Bachelor     |
=========================================================================================================
```

### Outputs Generated
- **`output/ranked_candidates.csv`**: Structured CSV suitable for spreadsheets.
- **`output/ranked_candidates.json`**: Formatted JSON for API ingestion.
- **`models/ranking_model.pkl`**: Serialized Random Forest Regressor model.

---

## Tradeoffs

For a detailed analysis of design tradeoffs (lexical vs. semantic matching, synthetic training data, rule-based extraction vs. NER, and performance constraints), see [tradeoffs.md](tradeoffs.md).

---

## Future Improvements

1. **OCR Support**: Add Optical Character Recognition (e.g. `pytesseract`) to parse scanned PDF resumes that do not contain digital text.
2. **Deep NER Models**: Replace regex-based feature extraction with fine-tuned transformer NER models (e.g., SpaCy or Hugging Face) to extract skills, organizations, and roles with high grammatical understanding.
3. **Active Learning Feedback Loop**: Implement a user interface where recruiters can thumbs-up/thumbs-down recommendations, automatically updating the training dataset and retraining the Random Forest model.
4. **LLM-Based Summarization**: Leverage Local LLMs (via llama.cpp or Ollama) to generate highly personalized candidate summaries and detailed screening feedback.
