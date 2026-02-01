from datasets import DatasetDict, Dataset
from typing import List, Dict, Optional, Union, Any, Tuple
import torch
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    EvalPrediction,
    EarlyStoppingCallback
)
import pickle
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, confusion_matrix
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class Model:
    """
    A wrapper class for transformer-based sequence classification models.
    
    This class provides functionality for training, evaluation, and prediction
    using Hugging Face's transformers library.
    """
    
    def __init__(
        self, 
        pretrained_path: Optional[str] = None, 
        model_name: str = "bert-base-multilingual-cased",
        num_labels: int = 3,  
        early_stopping_patience: int = 2,
        early_stopping_threshold: float = 0.0,
        **kwargs
    ):
        """
        Initialize the Model class.
        
        Args:
            pretrained_path: Path to a pretrained model file
            model_name: Name of the pretrained model to use
            num_labels: Number of classification labels (3 for sentiment)
            early_stopping_patience: Number of epochs to wait before early stopping
            early_stopping_threshold: Minimum change in monitored value to qualify as an improvement
            **kwargs: Additional arguments to pass to the model
        """
        self.pretrained_path = pretrained_path
        self.model_name = model_name
        self.num_labels = num_labels
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_threshold = early_stopping_threshold
        self.label_map = {0: "negative", 1: "neutral", 2: "positive"}
        self.__dict__.update(kwargs)

        try:
            if pretrained_path is not None:
                loaded_model = self.load(pretrained_path)
                self.__dict__.update(loaded_model.__dict__)
            else:
                self.init_model(**kwargs)
        except Exception as e:
            logger.error(f"Error initializing model: {str(e)}")
            raise

    def init_model(self, **kwargs) -> None:
        """Initialize the transformer model with specified configuration."""
        try:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=self.num_labels
            )
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            logger.info(f"Using device: {self.device}")
            self.model.to(self.device)
        except Exception as e:
            logger.error(f"Error initializing model: {str(e)}")
            raise

    def _convert_to_dataset(self, data: Dict[str, np.ndarray]) -> Dataset:
        """
        Convert numpy arrays to HuggingFace Dataset.
        
        Args:
            data: Dictionary containing numpy arrays
            
        Returns:
            HuggingFace Dataset
        """
        return Dataset.from_dict({
            "input_ids": data["input_ids"],
            "attention_mask": data["attention_mask"],
            "labels": data["labels"]
        })

    def train(
        self, 
        datasets: List[Dict[str, np.ndarray]], 
        training_args: Dict[str, Any]
    ) -> None:
        """
        Train the model using the provided datasets and training arguments.
        
        Args:
            datasets: List containing training and evaluation datasets
            training_args: Dictionary of training arguments
        """
        try:
            training_args = TrainingArguments(**training_args)
            
            early_stopping_callback = EarlyStoppingCallback(
                early_stopping_patience=self.early_stopping_patience,
                early_stopping_threshold=self.early_stopping_threshold
            )
            
            # Convert numpy arrays to datasets
            train_dataset = self._convert_to_dataset(datasets[0])
            eval_dataset = self._convert_to_dataset(datasets[1])
            
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                compute_metrics=self.compute_metrics,
                callbacks=[early_stopping_callback]
            )

            trainer.train()
            self.model = trainer.model
            
        except Exception as e:
            logger.error(f"Error during training: {str(e)}")
            raise

    def predict(self, data: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Make predictions on the input data.
        
        Args:
            data: Dictionary containing input_ids and attention_mask as numpy arrays
            
        Returns:
            Numpy array of predictions
        """
        self.model.eval()
        
        try:
            with torch.no_grad():
                # Convert numpy arrays to tensors
                input_ids = torch.tensor(data["input_ids"]).to(self.device)
                attention_mask = torch.tensor(data["attention_mask"]).to(self.device)
                
                # Get predictions
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask
                )
                
                # Get predictions
                predictions = torch.argmax(outputs.logits, dim=-1)
                
                return predictions.cpu().numpy()
                
        except Exception as e:
            logger.error(f"Error during prediction: {str(e)}")
            raise

    def compute_metrics(self, eval_pred: Union[EvalPrediction, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, float]:
        """
        Compute evaluation metrics for the model.
        
        Args:
            eval_pred: Either an EvalPrediction object or a tuple of (predictions, labels)
            
        Returns:
            Dictionary containing various evaluation metrics
        """
        # Handle both EvalPrediction and tuple inputs
        if isinstance(eval_pred, EvalPrediction):
            predictions, labels = eval_pred.predictions, eval_pred.label_ids
        else:
            predictions, labels = eval_pred
        
        # Önce shape kontrolü kaldır veya sadece label sayısını kontrol et
        if predictions.shape[0] != labels.shape[0]:
            raise ValueError(f"Sample size mismatch: predictions {predictions.shape[0]} != labels {labels.shape[0]}")

        # Logits ise argmax ile sınıf tahminine çevir
        if len(predictions.shape) > 1:
            predictions = np.argmax(predictions, axis=1)
        
        # Calculate confusion matrix
        cm = confusion_matrix(labels, predictions)
        
        # Calculate metrics for each class
        metrics = {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average='macro'),
            "weighted_f1": f1_score(labels, predictions, average='weighted'),
            "macro_precision": precision_score(labels, predictions, average='macro'),
            "macro_recall": recall_score(labels, predictions, average='macro')
        }
        
        # Add per-class metrics
        for i, label in self.label_map.items():
            metrics[f"{label}_f1"] = f1_score(labels, predictions, labels=[i], average='micro')
            metrics[f"{label}_precision"] = precision_score(labels, predictions, labels=[i], average='micro')
            metrics[f"{label}_recall"] = recall_score(labels, predictions, labels=[i], average='micro')
        
        # Add confusion matrix
        metrics["confusion_matrix"] = cm.tolist()
        
        return metrics

    def save(self, path: str) -> None:
        """
        Save the model to disk.
        
        Args:
            path: Path where the model should be saved
        """
        try:
            with open(path, 'wb') as f:
                pickle.dump(self, f)
            logger.info(f"Model saved successfully to {path}")
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise

    @classmethod
    def load(cls, path: str) -> 'Model':
        """
        Load a saved model from disk.
        
        Args:
            path: Path to the saved model file
            
        Returns:
            Loaded Model instance
        """
        try:
            with open(path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise