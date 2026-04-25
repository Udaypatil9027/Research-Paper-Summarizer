import nltk
nltk.download('punkt_tab')
nltk.download('punkt')
import torch
import numpy as np
from transformers import BartForConditionalGeneration, BartTokenizer
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple
import nltk
from nltk.tokenize import sent_tokenize


class ResearchPaperSummarizer:
    def __init__(self, model_name="facebook/bart-large-cnn"):
        """Initialize the hybrid summarizer"""
        
        # Abstractive model (BART)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = BartForConditionalGeneration.from_pretrained(model_name).to(self.device)
        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        
        # For extractive scoring
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
    def extractive_summarize(self, text: str, num_sentences: int = 10) -> List[str]:
        """
        Extract key sentences using semantic similarity and TextRank-like scoring
        """
        sentences = sent_tokenize(text)
        
        if len(sentences) <= num_sentences:
            return sentences
        
        # Get sentence embeddings
        embeddings = self.encoder.encode(sentences)
        
        # Calculate similarity matrix
        similarity_matrix = cosine_similarity(embeddings)
        
        # PageRank-style scoring (simplified)
        scores = self._calculate_sentence_importance(similarity_matrix)
        
        # Get top sentences
        top_indices = np.argsort(scores)[-num_sentences:][::-1]
        top_indices = sorted(top_indices)  # Keep original order
        
        return [sentences[i] for i in top_indices]
    
    def _calculate_sentence_importance(self, similarity_matrix: np.ndarray) -> np.ndarray:
        """Calculate sentence importance using eigenvector centrality"""
        # Normalize similarity matrix
        row_sums = similarity_matrix.sum(axis=1)
        normalized_matrix = similarity_matrix / row_sums[:, np.newaxis]
        
        # Power iteration for centrality
        n = len(similarity_matrix)
        scores = np.ones(n) / n
        damping = 0.85
        
        for _ in range(50):
            new_scores = (1 - damping) / n + damping * normalized_matrix.T @ scores
            if np.linalg.norm(new_scores - scores) < 1e-6:
                break
            scores = new_scores
            
        return scores
    
    def abstractive_summarize(self, text: str, max_length: int = 250, 
                              min_length: int = 100) -> str:
        """
        Generate abstractive summary using BART
        """
        # Truncate if too long (BART max 1024 tokens)
        inputs = self.tokenizer(text, max_length=1024, truncation=True, 
                                return_tensors="pt").to(self.device)
        
        summary_ids = self.model.generate(
            inputs["input_ids"],
            max_length=max_length,
            min_length=int(max_length * 0.6),
            length_penalty=1.2,   # better quality
            num_beams=6,          # better search
            early_stopping=True
        )
        
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary
    
    def hybrid_summarize(self, text: str, extractive_ratio: float = 0.3, 
                         max_summary_length: int = 300) -> str:
        """
        Combined approach: extract important parts, then rewrite abstractively
        """
        sentences = sent_tokenize(text)
        # Remove weak sentences
        sentences = [s for s in sentences if len(s.split()) > 8]

        text = " ".join(sentences)
        # For long documents, extract key sentences first
        if len(sentences) > 50:
            num_extract = max(15, int(len(sentences) * extractive_ratio))
            extracted = self.extractive_summarize(text, num_extract)
            processed_text = " ".join(extracted)
        else:
            processed_text = text
        
        # Then generate abstractive summary
        # Handle token limits
        if len(processed_text) > 4000:  # Rough estimate for 1024 tokens
            processed_text = processed_text[:4000]
        
        summary = self.abstractive_summarize(processed_text, max_summary_length)
        return summary
    
    def summarize_by_section(self, sections_dict: dict) -> dict:
        """Generate section-wise summaries for research papers"""
        section_summaries = {}
        
        for section_name, section_text in sections_dict.items():
            if len(section_text) > 100:
                summary = self.abstractive_summarize(section_text, max_length=100)
                section_summaries[section_name] = summary
                
        return section_summaries