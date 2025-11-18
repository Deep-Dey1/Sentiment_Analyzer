"""
Standalone Model Analysis Script
Run comprehensive analysis on an already-trained model
"""

import os
import torch
import numpy as np
from datasets import load_dataset
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification, Trainer, TrainingArguments
from analyzer import ModelAnalyzer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def analyze_trained_model(model_path, output_dir=None):
    """
    Run comprehensive analysis on a trained model
    
    Args:
        model_path: Path to the trained model directory
        output_dir: Where to save analysis results (defaults to model_path/analysis)
    """
    
    if output_dir is None:
        output_dir = os.path.dirname(model_path)
    
    logger.info("=" * 60)
    logger.info("🔍 COMPREHENSIVE MODEL ANALYSIS")
    logger.info("=" * 60)
    logger.info(f"Model: {model_path}")
    logger.info(f"Output: {output_dir}")
    logger.info("=" * 60 + "\n")
    
    # Load model and tokenizer
    logger.info("Loading model and tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    logger.info(f"✅ Model loaded on {device}")
    
    # Load test dataset
    logger.info("Loading IMDb test dataset...")
    dataset = load_dataset("imdb")
    test_dataset = dataset['test']
    
    # Tokenize
    logger.info("Tokenizing dataset...")
    def tokenize_function(examples):
        return tokenizer(examples['text'], padding='max_length', truncation=True, max_length=128)
    
    test_dataset = test_dataset.map(tokenize_function, batched=True)
    test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
    logger.info(f"✅ Tokenized {len(test_dataset)} samples")
    
    # Setup trainer for predictions
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_eval_batch_size=32,
        report_to="none"
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
    )
    
    # Get predictions
    logger.info("Generating predictions...")
    predictions = trainer.predict(test_dataset)
    y_true = predictions.label_ids
    y_pred = predictions.predictions.argmax(-1)
    y_pred_proba = torch.softmax(torch.tensor(predictions.predictions), dim=-1)[:, 1].numpy()
    
    # Get test texts
    test_texts = test_dataset['text'] if hasattr(test_dataset, 'text') else dataset['test']['text']
    
    logger.info("✅ Predictions generated\n")
    
    # Initialize analyzer
    analyzer = ModelAnalyzer(output_dir)
    
    # Run all analyses
    logger.info("=" * 60)
    logger.info("📊 GENERATING VISUALIZATIONS AND REPORTS")
    logger.info("=" * 60 + "\n")
    
    # 1. Confusion Matrix
    cm = analyzer.plot_confusion_matrix(y_true, y_pred)
    
    # 2. ROC Curve
    roc_auc, optimal_threshold = analyzer.plot_roc_curve(y_true, y_pred_proba)
    
    # 3. Precision-Recall Curve
    pr_auc = analyzer.plot_precision_recall_curve(y_true, y_pred_proba)
    
    # 4. Classification Report
    class_report = analyzer.generate_classification_report(y_true, y_pred)
    
    # 5. Prediction Analysis
    analyzer.analyze_predictions(test_texts, y_true, y_pred, y_pred_proba)
    
    # 6. Collect all metrics
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, matthews_corrcoef
    
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
    acc = accuracy_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)
    
    all_metrics = {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall,
        'mcc': mcc,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc,
        'optimal_threshold': optimal_threshold,
        'total_samples': len(y_true),
        'correct_predictions': int((y_true == y_pred).sum()),
        'incorrect_predictions': int((y_true != y_pred).sum()),
        'negative_precision': class_report['Negative']['precision'],
        'negative_recall': class_report['Negative']['recall'],
        'negative_f1': class_report['Negative']['f1-score'],
        'positive_precision': class_report['Positive']['precision'],
        'positive_recall': class_report['Positive']['recall'],
        'positive_f1': class_report['Positive']['f1-score'],
    }
    
    # 7. Metrics comparison
    analyzer.plot_metrics_comparison(all_metrics)
    
    # 8. Save metrics
    analyzer.save_metrics(all_metrics)
    
    # 9. Generate summary report
    analyzer.generate_summary_report(all_metrics)
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("✅ ANALYSIS COMPLETE!")
    logger.info("=" * 60)
    logger.info("\n📊 SUMMARY:")
    logger.info(f"  Accuracy:  {acc:.4f}")
    logger.info(f"  F1 Score:  {f1:.4f}")
    logger.info(f"  Precision: {precision:.4f}")
    logger.info(f"  Recall:    {recall:.4f}")
    logger.info(f"  ROC AUC:   {roc_auc:.4f}")
    logger.info(f"  MCC:       {mcc:.4f}")
    logger.info("\n📂 Files generated:")
    logger.info(f"  Plots:   {analyzer.plots_dir}")
    logger.info(f"  Reports: {analyzer.reports_dir}")
    logger.info(f"\n🌐 Open HTML report:")
    logger.info(f"  file://{os.path.abspath(os.path.join(analyzer.reports_dir, 'summary_report.html'))}")
    logger.info("=" * 60)

def main():
    """Main function"""
    import sys
    
    # Default model path
    default_path = "../models/distilbert-sentiment/final_model"
    
    # Check if custom path provided
    model_path = sys.argv[1] if len(sys.argv) > 1 else default_path
    
    # Check if model exists
    if not os.path.exists(model_path):
        logger.error(f"❌ Model not found at: {model_path}")
        logger.info("Please train the model first or provide correct path:")
        logger.info(f"  python analyze_model.py <path_to_model>")
        return
    
    # Run analysis
    analyze_trained_model(model_path)

if __name__ == "__main__":
    main()
