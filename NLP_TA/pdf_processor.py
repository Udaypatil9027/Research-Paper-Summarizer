import pdfplumber
import re
from typing import Dict

def extract_text_from_pdf(pdf_path: str) -> Dict:
    """Extract text from PDF with cleaning and section detection"""
    
    text_by_page = {}
    full_text = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text() or ""   # ✅ FIX: handle None
            
            if text.strip():
                text_by_page[page_num + 1] = text
                full_text += text + "\n"

    # ✅ Step 1: Basic cleaning
    full_text = clean_text(full_text)

    # ✅ Step 2: Detect sections
    sections = detect_sections(full_text)

    return {
        "full_text": full_text,
        "pages": text_by_page,
        "sections": sections,
        "word_count": len(full_text.split())
    }


# ✅ CLEANING FUNCTION (VERY IMPORTANT)
def clean_text(text: str) -> str:
    
    # Remove academic cover page content
    text = re.sub(r'(?i)submitted by.*', '', text)
    text = re.sub(r'(?i)department of.*', '', text)
    text = re.sub(r'(?i)institute of.*', '', text)
    text = re.sub(r'(?i)partial fulfillment.*', '', text)
    text = re.sub(r'(?i)semester project.*', '', text)
    # Remove repeated words (like "fo fo")
    text = re.sub(r'\b(\w+)\s+\1\b', r'\1', text)

    # Remove very short/noisy lines
    lines = text.split('.')
    lines = [line for line in lines if len(line.split()) > 6]
    text = '. '.join(lines)
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)

    # Remove phone numbers
    text = re.sub(r'\+?\d[\d\s\-]{8,}', '', text)

    # Remove unwanted lines (common in PDFs)
    text = re.sub(r'(?i)for confidential support.*', '', text)
    text = re.sub(r'(?i)suicide prevention.*', '', text)
    text = re.sub(r'(?i)all rights reserved.*', '', text)

    # Remove emails
    text = re.sub(r'\S+@\S+', '', text)

    # Remove non-ASCII characters
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)

    # Remove extra newlines
    text = re.sub(r'\n\s*\n', '\n\n', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def detect_sections(text: str) -> Dict:
    """Identify common research paper sections"""
    
    section_patterns = {
        "abstract": r'(?i)^abstract',
        "introduction": r'(?i)^introduction',
        "methodology": r'(?i)methodology|methods|approach',
        "results": r'(?i)results|findings',
        "discussion": r'(?i)discussion',
        "conclusion": r'(?i)conclusion|future work'
    }

    sections = {}
    lines = text.split('\n')

    for i, line in enumerate(lines[:150]):  # check more lines
        line = line.strip()

        for section_name, pattern in section_patterns.items():
            if re.search(pattern, line) and len(line) < 100:
                sections[section_name] = i

    return sections