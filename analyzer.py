import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
from typing import Dict, List
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util


class BookAnalyzerLLM:
    """
    Final polished local NLP pipeline:
    - Deterministic word count
    - Zero-shot emotion classification
    - Abstractive summarization
    - Semantic similarity-based book prediction
    """

    def __init__(self):

        # Zero-shot classifier for dominant emotion
        self.emotion_model = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli"
        )

        # High-quality summarization model
        self.summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn"
        )

        # Strong semantic embedding model
        self.embedder = SentenceTransformer("all-mpnet-base-v2")

        # Candidate emotion labels (controlled output)
        self.emotion_labels = ["joy", "sadness", "anger", "fear"]

        # Candidate books with thematic descriptions
        self.book_candidates = {
            "The Alchemist by Paulo Coelho":
                "A philosophical story about destiny, dreams, personal legend, and spiritual growth.",

            "Man’s Search for Meaning by Viktor Frankl":
                "A reflection on suffering, resilience, psychological strength, and finding meaning in hardship.",

            "To Kill a Mockingbird by Harper Lee":
                "A story centered on justice, morality, racial inequality, and loss of innocence."
        }

    # Word Count 
    @staticmethod
    def count_words(text: str) -> int:
        words = re.findall(r"\b\w+\b", text)
        return len(words)


    # Zero-Shot Emotion Detection
    def detect_emotion(self, text: str) -> str:
        result = self.emotion_model(
            text,
            candidate_labels=self.emotion_labels
        )
        return result["labels"][0].lower()

    # Abstractive Summarization

    def summarize_text(self, text: str) -> str:

        input_length = len(text.split())

        max_len = min(100, input_length)
        min_len = max(30, input_length // 2)

        summary = self.summarizer(
            text,
            max_length=max_len,
            min_length=min_len,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            clean_up_tokenization_spaces=True
        )

        return summary[0]["summary_text"].strip()

    # Semantic Book Prediction

    def predict_books(self, text: str) -> List[str]:

        text_embedding = self.embedder.encode(text, convert_to_tensor=True)

        book_scores = []

        for title, description in self.book_candidates.items():
            book_embedding = self.embedder.encode(description, convert_to_tensor=True)
            similarity = util.cos_sim(text_embedding, book_embedding)
            book_scores.append((title, similarity.item()))

        book_scores.sort(key=lambda x: x[1], reverse=True)

        return [title for title, _ in book_scores[:2]]


    # Full Analysis Pipeline

    def analyze_passage(self, text: str) -> Dict:
        return {
            "word_count": self.count_words(text),
            "emotion": self.detect_emotion(text),
            "possible_books": self.predict_books(text),
            "summary": self.summarize_text(text)
        }





