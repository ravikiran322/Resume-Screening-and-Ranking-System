# Project Tradeoffs and Design Decisions

Developing an automated resume screening system involves balancing extraction accuracy, speed, portability, and intelligence. Below is a detailed breakdown of the technical tradeoffs in this project.

---

## 1. NLP Similarity: Lexical (TF-IDF) vs. Semantic (SentenceTransformers)

### Lexical Matching (TF-IDF + Cosine Similarity)
- **Pros**: Extremely fast, requires no neural network downloads, zero CPU/GPU overhead, and strictly matches exact keywords specified by recruiters.
- **Cons**: Completely blind to synonyms. A resume with "Artificial Intelligence" and a job description with "Machine Learning" will have 0% lexical similarity on those terms.
- **Weight**: 30% of the overall decision matrix in our heuristic model.

### Semantic Matching (SentenceTransformers - `all-MiniLM-L6-v2`)
- **Pros**: Understands context and semantic equivalents (e.g., mapping "AWS" to "Amazon Web Services" or "Deep Learning" to "neural networks").
- **Cons**: High initial startup latency (requires downloading a 90MB model and running inference), requires PyTorch, and might score candidates highly based on generic corporate language rather than specific technical competencies.
- **Weight**: 30% of the overall decision matrix.

### Our Solution
We implemented a **hybrid approach**. We calculate both metrics and average them to get the `overall_similarity`. Crucially, we made the `sentence-transformers` library **dynamically loaded**. If PyTorch/transformers are not installed, the system automatically falls back to TF-IDF with zero crash risk.

---

## 2. Feature Extraction: Rules (Regex) vs. Deep NER Models

### Predefined Dictionaries and Word-Boundary Regex
- **Pros**: Deterministic, extremely fast, easy to expand, and has 100% precision for exact keyword groups (e.g., matching "Python" but not "Pythons").
- **Cons**: Low recall for novel technologies. If a candidate lists a new framework not in the dictionary, it will not be captured.
- **Application**: Used for **Skills** and **Education** extraction.

### Named Entity Recognition (NER)
- **Pros**: Generalizes to unseen text patterns. Can identify names, locations, and organizations dynamically.
- **Cons**: Standard NER models (like Spacy's default models) frequently misidentify programming languages as organization names or fail on short resume header structures.
- **Application**: We combined **NLTK's Part-of-Speech (POS) tagging and `ne_chunk` NER** to isolate candidate names from the header, with a strict line-based fallback for reliability.

---

## 3. Machine Learning: Synthetic Training vs. Real Datasets

### Synthetic Training Data
- **Pros**: Allowed us to train a `RandomForestRegressor` immediately. We could model the expected behavior (skills having the highest importance, followed by overall similarity and experience), teach the model to handle outliers, and establish a valid serialization pipeline (`joblib`) without violating candidate privacy or needing manually labeled datasets.
- **Cons**: The model learns our engineered formula and noise distribution. It does not contain real human recruiter bias or nuanced qualitative assessments (e.g. project impact).
- **Production Transition**: To deploy this, the synthetic model serves as a cold-start baseline. We would implement a logging loop to collect recruiter thumbs-up/thumbs-down signals and retrain the Random Forest on real interactions.

---

## 4. File Parsers: `pdfplumber` vs. `PyPDF2`

- **PyPDF2**: Very fast but highly prone to merging multi-column layouts horizontally. If a resume has a left column with "Skills" and a right column with "Work Experience", PyPDF2 read them line-by-line across columns, corrupting sentence structure.
- **pdfplumber**: Slower but reads multi-column layouts accurately by analyzing bounding boxes. We chose `pdfplumber` to maximize the extraction accuracy of feature headers and experience dates.
