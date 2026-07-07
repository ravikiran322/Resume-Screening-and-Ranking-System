import os
# No need to import built-in str from typing
import pdfplumber
import docx
from src.utils import logger, clean_text

def parse_pdf(file_path: str) -> str:
    """
    Extracts text from a PDF file using pdfplumber.
    """
    logger.info(f"Parsing PDF: {file_path}")
    text_content = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text()
                if page_text:
                    text_content.append(page_text)
                else:
                    logger.warning(f"Could not extract text from page {page_num} of {file_path}")
    except Exception as e:
        logger.error(f"Error parsing PDF file {file_path}: {e}")
        raise e
    
    return "\n".join(text_content)

def parse_docx(file_path: str) -> str:
    """
    Extracts text from a DOCX file, including paragraphs and tables.
    """
    logger.info(f"Parsing DOCX: {file_path}")
    try:
        doc = docx.Document(file_path)
        text_content = []
        
        # Extract text from paragraphs
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text_content.append(paragraph.text)
                
        # Extract text from tables (candidates often use tables to format sections)
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    text_content.append(" | ".join(row_text))
                    
        return "\n".join(text_content)
    except Exception as e:
        logger.error(f"Error parsing DOCX file {file_path}: {e}")
        raise e

def parse_txt(file_path: str) -> str:
    """
    Extracts text from a TXT file, trying utf-8 first and falling back to cp1252/latin-1.
    """
    logger.info(f"Parsing TXT: {file_path}")
    encodings = ["utf-8", "latin-1", "cp1252"]
    for encoding in encodings:
        try:
            with open(file_path, "r", encoding=encoding) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
        except Exception as e:
            logger.error(f"Error reading TXT file {file_path} with encoding {encoding}: {e}")
            raise e
            
    raise UnicodeDecodeError(f"Could not decode TXT file {file_path} using encodings: {encodings}")

def parse_resume(file_path: str) -> str:
    """
    Unified function that parses a resume based on its extension and cleans the text.
    Supported extensions: .pdf, .docx, .txt
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Resume file not found: {file_path}")
        
    _, ext = os.path.splitext(file_path.lower())
    
    raw_text = ""
    if ext == ".pdf":
        raw_text = parse_pdf(file_path)
    elif ext == ".docx":
        raw_text = parse_docx(file_path)
    elif ext in [".txt", ".md"]:
        raw_text = parse_txt(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Only PDF, DOCX, and TXT are supported.")
        
    cleaned = clean_text(raw_text)
    if not cleaned.strip():
        logger.warning(f"Extracted text from {file_path} is empty or whitespace-only.")
        
    return cleaned
