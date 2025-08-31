"""
Simple rule-based topic extraction for arXiv papers
No external LLM dependencies - uses keyword matching and NLP techniques
"""
import re
import logging
from typing import List, Set
from collections import Counter

logger = logging.getLogger(__name__)

class TopicExtractor:
    """Extract topics from paper abstracts using rule-based methods"""
    
    def __init__(self):
        """Initialize with predefined topic keywords"""
        logger.info("✅ Topic extractor initialized (rule-based, no LLM required)")
        
        # Define topic keywords and patterns
        self.topic_patterns = {
            # Core AI/ML topics
            "transformers": ["transformer", "attention mechanism", "self-attention", "bert", "gpt", "t5"],
            "llm": ["large language model", "llm", "language model", "pretrain", "foundation model"],
            "computer_vision": ["computer vision", "image classification", "object detection", "segmentation", "cnn"],
            "nlp": ["natural language", "nlp", "text generation", "sentiment analysis", "named entity"],
            "reinforcement_learning": ["reinforcement learning", "rl", "q-learning", "policy gradient", "actor-critic"],
            "deep_learning": ["deep learning", "neural network", "deep neural", "dnn", "backpropagation"],
            
            # Specific techniques
            "fine_tuning": ["fine-tun", "finetuning", "adapter", "lora", "qlora"],
            "rag": ["retrieval augmented", "rag", "retrieval-augmented", "vector search"],
            "prompting": ["prompt", "few-shot", "zero-shot", "in-context learning", "chain of thought"],
            "diffusion": ["diffusion model", "stable diffusion", "ddpm", "denoising"],
            
            # Applications
            "robotics": ["robot", "robotic", "manipulation", "navigation"],
            "healthcare": ["medical", "healthcare", "clinical", "diagnosis", "patient"],
            "optimization": ["optimization", "optimizer", "gradient descent", "adam", "sgd"],
            "efficiency": ["efficient", "compression", "pruning", "quantization", "distillation"],
            "benchmark": ["benchmark", "evaluation", "dataset", "metric", "leaderboard"],
        }
        
        # Compile regex patterns for efficiency
        self.compiled_patterns = {}
        for topic, keywords in self.topic_patterns.items():
            pattern = "|".join(r"\b" + re.escape(kw.lower()) + r"\b" for kw in keywords)
            self.compiled_patterns[topic] = re.compile(pattern, re.IGNORECASE)
    
    def extract_topics(self, title: str, abstract: str, categories: List[str]) -> List[str]:
        """
        Extract topics from paper title and abstract using keyword matching
        
        Args:
            title: Paper title
            abstract: Paper abstract
            categories: Paper categories from arXiv
            
        Returns:
            List of identified topics
        """
        # Combine title and abstract for analysis
        text = f"{title} {abstract}".lower()
        
        # Find matching topics
        topics = set()
        topic_scores = {}
        
        # Check each topic pattern
        for topic, pattern in self.compiled_patterns.items():
            matches = pattern.findall(text)
            if matches:
                # Score based on number of matches
                score = len(matches)
                topic_scores[topic] = score
                topics.add(topic)
        
        # Add category-based topics
        category_topics = self._extract_from_categories(categories)
        topics.update(category_topics)
        
        # Sort topics by relevance score and limit to top 10
        sorted_topics = sorted(topic_scores.items(), key=lambda x: x[1], reverse=True)
        top_topics = [topic for topic, _ in sorted_topics[:10]]
        
        # Add any category topics not in top topics
        for cat_topic in category_topics:
            if cat_topic not in top_topics:
                top_topics.append(cat_topic)
        
        # Ensure we have at least some topics
        if not top_topics:
            # Fallback to general topics based on categories
            if any("cs.LG" in cat or "stat.ML" in cat for cat in categories):
                top_topics.append("machine_learning")
            if any("cs.CV" in cat for cat in categories):
                top_topics.append("computer_vision")
            if any("cs.CL" in cat for cat in categories):
                top_topics.append("nlp")
        
        logger.debug(f"Extracted {len(top_topics)} topics from paper")
        return top_topics[:10]  # Return maximum 10 topics
    
    def _extract_from_categories(self, categories: List[str]) -> Set[str]:
        """Extract topics based on arXiv categories"""
        topics = set()
        
        category_mapping = {
            "cs.LG": ["machine_learning", "deep_learning"],
            "cs.CV": ["computer_vision"],
            "cs.CL": ["nlp"],
            "cs.AI": ["artificial_intelligence"],
            "cs.RO": ["robotics"],
            "stat.ML": ["machine_learning"],
        }
        
        for category in categories:
            # Extract main category (e.g., "cs.LG" from "cs.LG")
            main_cat = category.split()[0] if " " in category else category
            if main_cat in category_mapping:
                topics.update(category_mapping[main_cat])
        
        return topics
    
    def extract_topics_batch(self, papers: List[dict]) -> dict:
        """
        Extract topics for multiple papers efficiently
        
        Args:
            papers: List of paper dictionaries with title and abstract
            
        Returns:
            Dictionary mapping arxiv_id to topics
        """
        results = {}
        
        for paper in papers:
            arxiv_id = paper.get('arxiv_id', '')
            title = paper.get('title', '')
            abstract = paper.get('abstract', '')
            categories = paper.get('categories', [])
            
            if arxiv_id and title and abstract:
                topics = self.extract_topics(title, abstract, categories)
                results[arxiv_id] = topics
                logger.debug(f"Extracted {len(topics)} topics for {arxiv_id}")
                
        return results


# For backward compatibility with old code
TopicExtractorGemini = TopicExtractor