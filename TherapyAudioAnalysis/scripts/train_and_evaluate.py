import pandas as pd
from utils.preprocessing import TextPreprocessor
from utils.model import Model
import logging
from typing import Dict
import json

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Models to test
MODELS = {
    "dbmdz/bert-base-turkish-cased": "BERT (Turkish)",
    "dbmdz/distilbert-base-turkish-cased": "DistilBERT (Turkish)",
    "dbmdz/electra-base-turkish-cased-discriminator": "ELECTRA (Turkish)",
    "dbmdz/convbert-base-turkish-cased": "ConvBERT (Turkish)",
    "TURKCELL/roberta-base-turkish-uncased": "RoBERTa (Turkish)",
}

def load_data(file_path: str) -> pd.DataFrame:
    """
    Load data from CSV file.
    
    Args:
        file_path: Path to the Excel file
        
    Returns:
        DataFrame containing the loaded data
    """
    try:
        df = pd.read_csv(file_path)
        logger.info(f"Data loaded successfully. Total {len(df)} samples.")
        return df
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise

def prepare_data_for_model(
    model_name: str,
    texts: list,
    labels: list
) -> Dict:
    """
    Prepare data using the model's specific tokenizer.
    
    Args:
        model_name: Name of the model to use
        texts: List of input texts
        labels: List of labels
        
    Returns:
        Dictionary containing prepared datasets
    """
    try:
        logger.info(f"Preparing data for {MODELS[model_name]}...")
        
        # Create a new preprocessor for each model
        preprocessor = TextPreprocessor(
            model_name=model_name,
            max_length=512
        )
        
        # Prepare the data
        datasets = preprocessor.prepare_dataset(
            texts=texts,
            labels=labels
        )
        
        logger.info(f"Data preparation completed for {MODELS[model_name]}.")
        return datasets
        
    except Exception as e:
        logger.error(f"Error preparing data for {MODELS[model_name]}: {str(e)}")
        raise

def train_and_evaluate_model(
    model_name: str,
    datasets: Dict,
    training_args: Dict
) -> Dict:
    """
    Train and evaluate a specific model.
    
    Args:
        model_name: Name of the model to train
        datasets: Dictionary containing prepared datasets
        training_args: Dictionary of training arguments
        
    Returns:
        Dictionary containing evaluation metrics
    """
    try:
        logger.info(f"Training {MODELS[model_name]}...")
        
        # Create model
        model = Model(
            model_name=model_name,
            num_labels=3
        )
        
        # Train model
        model.train(
            datasets=[datasets["train"], datasets["validation"]],
            training_args=training_args
        )
        
        # Evaluate on test set
        test_predictions = model.predict(datasets["test"])
        
        # Calculate metrics
        metrics = model.compute_metrics(
            (test_predictions, datasets["test"]["labels"])
        )
        
        logger.info(f"Training completed for {MODELS[model_name]}.")
        return metrics
        
    except Exception as e:
        logger.error(f"Error training {MODELS[model_name]}: {str(e)}")
        return None

def main():
    """
    Loads the dataset, prepares data for each model, trains and evaluates each model,
    and saves all evaluation results to a JSON file at the end.

    This function iterates over a set of predefined transformer models, prepares the data
    for each model using its tokenizer, trains the model, evaluates it on the test set,
    and collects the results. After all models are processed, the results are written
    to 'all_results.json' in the project root directory.
    """
    # Load data
    df = load_data("Data/data.csv")
    texts = df["Text"].tolist()
    labels = df["Label"].tolist()
    
    # Training parameters
    training_args = {
        "output_dir": "./results",
        "num_train_epochs": 7,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 16,
        "warmup_steps": 500,
        "weight_decay": 0.01,
        "logging_dir": "./logs",
        "logging_steps": 100,
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "weighted_f1",
        "greater_is_better": True,
        "save_total_limit": 3,
        "report_to": "none"
    }
    
    # Dictionary to store all results
    all_results = {}
    
    for model_name, model_display_name in MODELS.items():
        logger.info(f"\nStarting process for {model_display_name}...")
        
        try:
            # Prepare data with model-specific tokenizer
            datasets = prepare_data_for_model(
                model_name=model_name,
                texts=texts,
                labels=labels
            )
            
            # Train and evaluate model
            results = train_and_evaluate_model(
                model_name=model_name,
                datasets=datasets,
                training_args=training_args
            )
            
            if results:
                all_results[model_display_name] = results
                
        except Exception as e:
            logger.error(f"Error during process for {model_display_name}: {str(e)}")
            continue

    # After the training loop, write all results to a file
    results_path = "all_results.json"
    try:
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=4)
        logger.info(f"All results have been saved to {results_path}.")
    except Exception as e:
        logger.error(f"An error occurred while writing results to file: {str(e)}")

if __name__ == "__main__":
    main()