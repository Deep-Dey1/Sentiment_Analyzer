"""
DistilBERT Fine-tuning for Sentiment Analysis
Optimized for GTX 1650 GPU and Intel i5 CPU
"""

# Disable TensorFlow (we only need PyTorch)
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = 'true'
os.environ['TRANSFORMERS_OFFLINE'] = '0'

import yaml
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef
import logging
from analyzer import ModelAnalyzer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SentimentAnalyzerTrainer:
    def __init__(self, config_path):
        """Initialize the trainer with configuration"""
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        
        self.tokenizer = None
        self.model = None
        self.dataset = None
        self.analyzer = ModelAnalyzer(self.config['training']['output_dir'])
        
    def load_and_prepare_dataset(self):
        """Load and preprocess the dataset"""
        logger.info(f"Loading dataset: {self.config['dataset']['name']}")
        
        # Load IMDb dataset
        dataset = load_dataset(self.config['dataset']['name'])
        
        # Split validation from training if needed
        if self.config['dataset']['validation_split'] > 0:
            train_val_split = dataset['train'].train_test_split(
                test_size=self.config['dataset']['validation_split'],
                seed=42
            )
            self.dataset = {
                'train': train_val_split['train'],
                'validation': train_val_split['test'],
                'test': dataset['test']
            }
        else:
            self.dataset = dataset
        
        logger.info(f"Dataset loaded successfully!")
        logger.info(f"Training samples: {len(self.dataset['train'])}")
        logger.info(f"Validation samples: {len(self.dataset['validation'])}")
        logger.info(f"Test samples: {len(self.dataset['test'])}")
        
    def tokenize_dataset(self):
        """Tokenize the dataset"""
        logger.info("Loading tokenizer...")
        self.tokenizer = DistilBertTokenizer.from_pretrained(
            self.config['model']['name']
        )
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'],
                padding='max_length',
                truncation=True,
                max_length=self.config['model']['max_length']
            )
        
        logger.info("Tokenizing dataset...")
        self.dataset = {
            split: data.map(tokenize_function, batched=True)
            for split, data in self.dataset.items()
        }
        
        # Format for PyTorch
        for split in self.dataset:
            self.dataset[split].set_format(
                type='torch',
                columns=['input_ids', 'attention_mask', 'label']
            )
        
        logger.info("Tokenization complete!")
        
    def load_model(self):
        """Load the pre-trained model"""
        logger.info(f"Loading model: {self.config['model']['name']}")
        
        self.model = DistilBertForSequenceClassification.from_pretrained(
            self.config['model']['name'],
            num_labels=self.config['model']['num_labels']
        )
        
        logger.info("Model loaded successfully!")
        
    def compute_metrics(self, pred):
        """Compute evaluation metrics"""
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)
        probs = torch.softmax(torch.tensor(pred.predictions), dim=-1)[:, 1].numpy()
        
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, average='binary'
        )
        acc = accuracy_score(labels, preds)
        mcc = matthews_corrcoef(labels, preds)
        
        return {
            'accuracy': acc,
            'f1': f1,
            'precision': precision,
            'recall': recall,
            'mcc': mcc
        }
    
    def train(self):
        """Train the model"""
        logger.info("Setting up training arguments...")
        
        training_args = TrainingArguments(
            output_dir=self.config['training']['output_dir'],
            num_train_epochs=self.config['training']['num_epochs'],
            per_device_train_batch_size=self.config['training']['batch_size'],
            per_device_eval_batch_size=self.config['evaluation']['batch_size'],
            learning_rate=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay'],
            warmup_steps=self.config['training']['warmup_steps'],
            logging_steps=self.config['training']['logging_steps'],
            save_steps=self.config['training']['save_steps'],
            eval_steps=self.config['training']['eval_steps'],
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
            save_total_limit=self.config['training']['save_total_limit'],
            fp16=self.config['training']['fp16'] and torch.cuda.is_available(),
            gradient_accumulation_steps=self.config['training']['gradient_accumulation_steps'],
            dataloader_num_workers=self.config['training']['dataloader_num_workers'],
            logging_dir=f"{self.config['training']['output_dir']}/logs",
            report_to="none",  # Disable wandb/tensorboard for now
        )
        
        # Early stopping callback
        early_stopping = EarlyStoppingCallback(
            early_stopping_patience=self.config['training']['early_stopping_patience'],
            early_stopping_threshold=self.config['training']['early_stopping_threshold']
        )
        
        logger.info("Initializing trainer...")
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset['train'],
            eval_dataset=self.dataset['validation'],
            compute_metrics=self.compute_metrics,
            callbacks=[early_stopping]
        )
        
        logger.info("Starting training...")
        logger.info("=" * 50)
        
        # Train the model
        trainer.train()
        
        logger.info("=" * 50)
        logger.info("Training complete!")
        
        # Evaluate on test set
        logger.info("Evaluating on test set...")
        test_results = trainer.evaluate(self.dataset['test'])
        
        logger.info("Test Results:")
        for key, value in test_results.items():
            logger.info(f"  {key}: {value:.4f}")
        
        # === COMPREHENSIVE ANALYSIS ===
        logger.info("\n" + "=" * 50)
        logger.info("🔍 STARTING COMPREHENSIVE ANALYSIS")
        logger.info("=" * 50 + "\n")
        
        # 1. Plot training curves
        self.analyzer.plot_training_curves(trainer)
        
        # 2. Get predictions for test set
        logger.info("Generating predictions for analysis...")
        predictions = trainer.predict(self.dataset['test'])
        y_true = predictions.label_ids
        y_pred = predictions.predictions.argmax(-1)
        y_pred_proba = torch.softmax(torch.tensor(predictions.predictions), dim=-1)[:, 1].numpy()
        
        # Get texts from dataset
        test_texts = self.dataset['test']['text'] if hasattr(self.dataset['test'], 'text') else []
        
        # 3. Confusion Matrix
        cm = self.analyzer.plot_confusion_matrix(y_true, y_pred)
        
        # 4. ROC Curve
        roc_auc, optimal_threshold = self.analyzer.plot_roc_curve(y_true, y_pred_proba)
        
        # 5. Precision-Recall Curve
        pr_auc = self.analyzer.plot_precision_recall_curve(y_true, y_pred_proba)
        
        # 6. Classification Report
        class_report = self.analyzer.generate_classification_report(y_true, y_pred)
        
        # 7. Collect all metrics
        all_metrics = {
            **test_results,
            'roc_auc': roc_auc,
            'pr_auc': pr_auc,
            'optimal_threshold': optimal_threshold,
            'total_samples': len(y_true),
            'correct_predictions': (y_true == y_pred).sum(),
            'incorrect_predictions': (y_true != y_pred).sum(),
        }
        
        # Add per-class metrics from classification report
        all_metrics['negative_precision'] = class_report['Negative']['precision']
        all_metrics['negative_recall'] = class_report['Negative']['recall']
        all_metrics['negative_f1'] = class_report['Negative']['f1-score']
        all_metrics['positive_precision'] = class_report['Positive']['precision']
        all_metrics['positive_recall'] = class_report['Positive']['recall']
        all_metrics['positive_f1'] = class_report['Positive']['f1-score']
        
        # 8. Metrics comparison plot
        self.analyzer.plot_metrics_comparison(all_metrics)
        
        # 9. Analyze predictions (sample incorrect/correct cases)
        if test_texts:
            self.analyzer.analyze_predictions(test_texts, y_true, y_pred, y_pred_proba)
        
        # 10. Save all metrics
        self.analyzer.save_metrics(all_metrics)
        
        # 11. Generate HTML summary report
        self.analyzer.generate_summary_report(all_metrics)
        
        logger.info("\n" + "=" * 50)
        logger.info("✅ ANALYSIS COMPLETE!")
        logger.info("=" * 50)
        logger.info(f"📂 All analysis files saved to:")
        logger.info(f"   {self.analyzer.analysis_dir}")
        logger.info(f"   - Plots: {self.analyzer.plots_dir}")
        logger.info(f"   - Reports: {self.analyzer.reports_dir}")
        logger.info("=" * 50 + "\n")
        
        # Save the final model
        final_model_path = os.path.join(self.config['training']['output_dir'], 'final_model')
        logger.info(f"Saving final model to {final_model_path}")
        trainer.save_model(final_model_path)
        self.tokenizer.save_pretrained(final_model_path)
        
        logger.info("Model saved successfully!")
        
        return all_metrics

def main():
    """Main training function"""
    # Path to config file
    config_path = "../configs/training_config.yaml"
    
    # Initialize trainer
    logger.info("Initializing Sentiment Analyzer Trainer...")
    trainer = SentimentAnalyzerTrainer(config_path)
    
    # Load and prepare data
    trainer.load_and_prepare_dataset()
    trainer.tokenize_dataset()
    
    # Load model
    trainer.load_model()
    
    # Train
    results = trainer.train()
    
    logger.info("All done! 🎉")
    logger.info(f"Model saved to: {trainer.config['training']['output_dir']}/final_model")

if __name__ == "__main__":
    main()
