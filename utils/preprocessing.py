import re
import pandas as pd
import numpy as np
from typing import List, Dict, Union, Optional
from transformers import AutoTokenizer
import logging
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextPreprocessor:
    """
    A class for preprocessing text data for transformer models.
    Handles text cleaning, tokenization, and dataset preparation for sentiment analysis.
    """
    
    def __init__(
        self,
        model_name: str = "bert-base-multilingual-cased",
        max_length: int = 512,
        test_size: float = 0.2,
        random_state: int = 42
    ):
        """
        Initialize the TextPreprocessor.
        
        Args:
            model_name: Name of the pretrained model to use for tokenization
            max_length: Maximum sequence length for tokenization
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
        """
        self.model_name = model_name
        self.max_length = max_length
        self.test_size = test_size
        self.random_state = random_state
        
        # Sentiment label mapping
        self.label_map = {
            "negative": 0,
            "neutral": 1,
            "positive": 2
        }
        self.reverse_label_map = {v: k for k, v in self.label_map.items()}
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            logger.info(f"Tokenizer loaded successfully from {model_name}")
        except Exception as e:
            logger.error(f"Error loading tokenizer: {str(e)}")
            raise

    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Input text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
            
            
        # Remove special characters and extra whitespace
        text = re.sub(r'[^\w\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text)
        
        # Remove numbers
        text = re.sub(r'\d+', '', text)
        
        return text.strip()

    def convert_labels(self, labels: List[str]) -> List[int]:
        """
        Convert string labels to numeric labels.
        
        Args:
            labels: List of string labels (negative, neutral, positive)
            
        Returns:
            List of numeric labels (0, 1, 2)
        """
        try:
            return [self.label_map[label.lower()] for label in labels]
        except KeyError as e:
            logger.error(f"Invalid label found: {str(e)}")
            raise ValueError(f"Labels must be one of: {list(self.label_map.keys())}")

    def tokenize_text(
        self,
        texts: List[str],
        labels: Optional[List[Union[str, int]]] = None
    ) -> Dict[str, np.ndarray]:
        """
        Tokenize a list of texts.
        
        Args:
            texts: List of input texts
            labels: Optional list of labels (can be strings or integers)
            
        Returns:
            Dictionary containing tokenized inputs
        """
        try:
            # Clean texts
            cleaned_texts = [self.clean_text(text) for text in texts]
            
            # Tokenize
            tokenized = self.tokenizer(
                cleaned_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np"
            )
            
            # Prepare result dictionary
            result = {
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"]
            }
            
            if labels is not None:
                # Convert string labels to integers if necessary
                if isinstance(labels[0], str):
                    labels = self.convert_labels(labels)
                result["labels"] = np.array(labels)
                
            return result
            
        except Exception as e:
            logger.error(f"Error during tokenization: {str(e)}")
            raise

    def prepare_dataset(
        self,
        texts: List[str],
        labels: List[Union[str, int]],
        val_size: float = 0.1
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Prepare train, validation, and test datasets.
        
        Args:
            texts: List of input texts
            labels: List of labels (can be strings or integers)
            val_size: Proportion of data to use for validation
            
        Returns:
            Dictionary containing train, validation, and test datasets
        """
        try:
            # Convert string labels to integers if necessary
            if isinstance(labels[0], str):
                labels = self.convert_labels(labels)
            
            # First split into train+val and test
            train_val_texts, test_texts, train_val_labels, test_labels = train_test_split(
                texts, labels,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=labels
            )
            
            # Then split train+val into train and val
            train_texts, val_texts, train_labels, val_labels = train_test_split(
                train_val_texts, train_val_labels,
                test_size=val_size,
                random_state=self.random_state,
                stratify=train_val_labels
            )
            
            # Tokenize each split
            train_data = self.tokenize_text(train_texts, train_labels)
            val_data = self.tokenize_text(val_texts, val_labels)
            test_data = self.tokenize_text(test_texts, test_labels)
            
            return {
                "train": train_data,
                "validation": val_data,
                "test": test_data
            }
            
        except Exception as e:
            logger.error(f"Error preparing dataset: {str(e)}")
            raise

    def prepare_single_text(self, text: str) -> Dict[str, np.ndarray]:
        """
        Prepare a single text for prediction.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary containing tokenized input
        """
        try:
            return self.tokenize_text([text])
        except Exception as e:
            logger.error(f"Error preparing single text: {str(e)}")
            raise

    def load_and_prepare_data(
        self,
        file_path: str,
        text_column: str,
        label_column: str
    ) -> Dict[str, Dict[str, np.ndarray]]:
        """
        Load data from a file and prepare it for training.
        
        Args:
            file_path: Path to the data file
            text_column: Name of the column containing texts
            label_column: Name of the column containing labels
            
        Returns:
            Dictionary containing prepared datasets
        """
        try:
            # Load data
            df = pd.read_csv(file_path)
            
            # Extract texts and labels
            texts = df[text_column].tolist()
            labels = df[label_column].tolist()
            
            # Validate labels
            invalid_labels = set(labels) - set(self.label_map.keys())
            if invalid_labels:
                raise ValueError(f"Invalid labels found: {invalid_labels}. Valid labels are: {list(self.label_map.keys())}")
            
            # Prepare datasets
            return self.prepare_dataset(texts, labels)
            
        except Exception as e:
            logger.error(f"Error loading and preparing data: {str(e)}")
            raise 