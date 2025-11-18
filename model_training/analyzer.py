"""
Comprehensive Model Analysis and Visualization Module
Generates all possible training and performance metrics
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.metrics import (
    confusion_matrix, 
    classification_report,
    roc_curve, 
    auc,
    precision_recall_curve,
    f1_score,
    matthews_corrcoef
)
from datetime import datetime
import torch

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

class ModelAnalyzer:
    """Comprehensive model analysis and visualization"""
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.analysis_dir = os.path.join(output_dir, 'analysis')
        self.plots_dir = os.path.join(self.analysis_dir, 'plots')
        self.reports_dir = os.path.join(self.analysis_dir, 'reports')
        
        # Create directories
        os.makedirs(self.plots_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)
        
        self.metrics = {}
        self.training_history = []
        
    def log_training_step(self, epoch, step, loss, learning_rate, metrics=None):
        """Log training step metrics"""
        log_entry = {
            'epoch': epoch,
            'step': step,
            'loss': loss,
            'learning_rate': learning_rate,
            'timestamp': datetime.now().isoformat()
        }
        if metrics:
            log_entry.update(metrics)
        
        self.training_history.append(log_entry)
    
    def plot_training_curves(self, trainer):
        """Plot comprehensive training curves"""
        print("📊 Generating training curves...")
        
        # Extract training history from trainer
        log_history = trainer.state.log_history
        
        # Separate training and evaluation logs
        train_logs = [log for log in log_history if 'loss' in log]
        eval_logs = [log for log in log_history if 'eval_loss' in log]
        
        if not train_logs or not eval_logs:
            print("⚠️  Insufficient training history for plotting")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Training Progress Analysis', fontsize=16, fontweight='bold')
        
        # 1. Training & Validation Loss
        train_steps = [log.get('step', i) for i, log in enumerate(train_logs)]
        train_loss = [log['loss'] for log in train_logs]
        eval_steps = [log.get('step', 0) for log in eval_logs]
        eval_loss = [log['eval_loss'] for log in eval_logs]
        
        axes[0, 0].plot(train_steps, train_loss, label='Training Loss', color='#2E86AB', linewidth=2)
        axes[0, 0].plot(eval_steps, eval_loss, label='Validation Loss', color='#A23B72', linewidth=2, linestyle='--')
        axes[0, 0].set_xlabel('Steps', fontweight='bold')
        axes[0, 0].set_ylabel('Loss', fontweight='bold')
        axes[0, 0].set_title('Training & Validation Loss', fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Validation Accuracy
        eval_acc = [log.get('eval_accuracy', 0) for log in eval_logs if 'eval_accuracy' in log]
        if eval_acc:
            axes[0, 1].plot(eval_steps[:len(eval_acc)], eval_acc, color='#F18F01', linewidth=2, marker='o')
            axes[0, 1].set_xlabel('Steps', fontweight='bold')
            axes[0, 1].set_ylabel('Accuracy', fontweight='bold')
            axes[0, 1].set_title('Validation Accuracy Over Time', fontweight='bold')
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].set_ylim([min(eval_acc) - 0.05, 1.0])
        
        # 3. Learning Rate Schedule
        learning_rates = [log.get('learning_rate', 0) for log in train_logs if 'learning_rate' in log]
        if learning_rates:
            axes[1, 0].plot(train_steps[:len(learning_rates)], learning_rates, color='#06A77D', linewidth=2)
            axes[1, 0].set_xlabel('Steps', fontweight='bold')
            axes[1, 0].set_ylabel('Learning Rate', fontweight='bold')
            axes[1, 0].set_title('Learning Rate Schedule', fontweight='bold')
            axes[1, 0].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
            axes[1, 0].grid(True, alpha=0.3)
        
        # 4. F1 Score Evolution
        eval_f1 = [log.get('eval_f1', 0) for log in eval_logs if 'eval_f1' in log]
        if eval_f1:
            axes[1, 1].plot(eval_steps[:len(eval_f1)], eval_f1, color='#C73E1D', linewidth=2, marker='s')
            axes[1, 1].set_xlabel('Steps', fontweight='bold')
            axes[1, 1].set_ylabel('F1 Score', fontweight='bold')
            axes[1, 1].set_title('F1 Score Evolution', fontweight='bold')
            axes[1, 1].grid(True, alpha=0.3)
            axes[1, 1].set_ylim([min(eval_f1) - 0.05, 1.0])
        
        plt.tight_layout()
        save_path = os.path.join(self.plots_dir, 'training_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved: {save_path}")
        
        # Interactive version with Plotly
        self._plot_interactive_training_curves(train_logs, eval_logs)
    
    def _plot_interactive_training_curves(self, train_logs, eval_logs):
        """Create interactive training curves with Plotly"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Training & Validation Loss', 'Validation Accuracy', 
                          'Learning Rate Schedule', 'F1 Score Evolution'),
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Training & Validation Loss
        train_steps = [log.get('step', i) for i, log in enumerate(train_logs)]
        train_loss = [log['loss'] for log in train_logs]
        eval_steps = [log.get('step', 0) for log in eval_logs]
        eval_loss = [log['eval_loss'] for log in eval_logs]
        
        fig.add_trace(go.Scatter(x=train_steps, y=train_loss, name='Training Loss',
                                line=dict(color='#2E86AB', width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=eval_steps, y=eval_loss, name='Validation Loss',
                                line=dict(color='#A23B72', width=2, dash='dash')), row=1, col=1)
        
        # Validation Accuracy
        eval_acc = [log.get('eval_accuracy', 0) for log in eval_logs if 'eval_accuracy' in log]
        if eval_acc:
            fig.add_trace(go.Scatter(x=eval_steps[:len(eval_acc)], y=eval_acc, 
                                    name='Validation Accuracy',
                                    line=dict(color='#F18F01', width=2),
                                    mode='lines+markers'), row=1, col=2)
        
        # Learning Rate
        learning_rates = [log.get('learning_rate', 0) for log in train_logs if 'learning_rate' in log]
        if learning_rates:
            fig.add_trace(go.Scatter(x=train_steps[:len(learning_rates)], y=learning_rates,
                                    name='Learning Rate',
                                    line=dict(color='#06A77D', width=2)), row=2, col=1)
        
        # F1 Score
        eval_f1 = [log.get('eval_f1', 0) for log in eval_logs if 'eval_f1' in log]
        if eval_f1:
            fig.add_trace(go.Scatter(x=eval_steps[:len(eval_f1)], y=eval_f1,
                                    name='F1 Score',
                                    line=dict(color='#C73E1D', width=2),
                                    mode='lines+markers'), row=2, col=2)
        
        fig.update_layout(height=900, showlegend=True, 
                         title_text="Interactive Training Progress Analysis",
                         title_font_size=20)
        
        save_path = os.path.join(self.plots_dir, 'training_curves_interactive.html')
        fig.write_html(save_path)
        print(f"✅ Saved interactive: {save_path}")
    
    def plot_confusion_matrix(self, y_true, y_pred, labels=['Negative', 'Positive']):
        """Plot confusion matrix with detailed annotations"""
        print("📊 Generating confusion matrix...")
        
        cm = confusion_matrix(y_true, y_pred)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot with percentages and counts
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Count'}, ax=ax)
        
        # Add percentages
        for i in range(len(labels)):
            for j in range(len(labels)):
                percentage = cm[i, j] / cm[i].sum() * 100
                text = ax.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)',
                             ha="center", va="center", color="gray", fontsize=10)
        
        ax.set_ylabel('True Label', fontweight='bold', fontsize=12)
        ax.set_xlabel('Predicted Label', fontweight='bold', fontsize=12)
        ax.set_title('Confusion Matrix\n(with percentages)', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        save_path = os.path.join(self.plots_dir, 'confusion_matrix.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved: {save_path}")
        
        # Normalized confusion matrix
        self._plot_normalized_confusion_matrix(cm, labels)
        
        return cm
    
    def _plot_normalized_confusion_matrix(self, cm, labels):
        """Plot normalized confusion matrix"""
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='RdYlGn',
                   xticklabels=labels, yticklabels=labels,
                   vmin=0, vmax=1, ax=ax)
        
        ax.set_ylabel('True Label', fontweight='bold', fontsize=12)
        ax.set_xlabel('Predicted Label', fontweight='bold', fontsize=12)
        ax.set_title('Normalized Confusion Matrix', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        save_path = os.path.join(self.plots_dir, 'confusion_matrix_normalized.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved normalized: {save_path}")
    
    def plot_roc_curve(self, y_true, y_pred_proba):
        """Plot ROC curve and calculate AUC"""
        print("📊 Generating ROC curve...")
        
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        # Find optimal threshold (Youden's J statistic)
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Plot ROC curve
        ax.plot(fpr, tpr, color='#2E86AB', linewidth=3, 
               label=f'ROC Curve (AUC = {roc_auc:.4f})')
        ax.plot([0, 1], [0, 1], color='gray', linestyle='--', linewidth=2, label='Random Classifier')
        
        # Mark optimal threshold
        ax.scatter(fpr[optimal_idx], tpr[optimal_idx], color='red', s=200, 
                  marker='*', label=f'Optimal Threshold = {optimal_threshold:.3f}', zorder=5)
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate', fontweight='bold', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontweight='bold', fontsize=12)
        ax.set_title('ROC Curve - Receiver Operating Characteristic', fontweight='bold', fontsize=14)
        ax.legend(loc="lower right", fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.plots_dir, 'roc_curve.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved: {save_path}")
        
        self.metrics['roc_auc'] = roc_auc
        self.metrics['optimal_threshold'] = optimal_threshold
        
        return roc_auc, optimal_threshold
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba):
        """Plot Precision-Recall curve"""
        print("📊 Generating Precision-Recall curve...")
        
        precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        # Find optimal threshold (maximize F1)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else thresholds[-1]
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        ax.plot(recall, precision, color='#A23B72', linewidth=3,
               label=f'PR Curve (AUC = {pr_auc:.4f})')
        ax.scatter(recall[optimal_idx], precision[optimal_idx], color='red', s=200,
                  marker='*', label=f'Max F1 Threshold = {optimal_threshold:.3f}', zorder=5)
        
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('Recall', fontweight='bold', fontsize=12)
        ax.set_ylabel('Precision', fontweight='bold', fontsize=12)
        ax.set_title('Precision-Recall Curve', fontweight='bold', fontsize=14)
        ax.legend(loc="lower left", fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.plots_dir, 'precision_recall_curve.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved: {save_path}")
        
        self.metrics['pr_auc'] = pr_auc
        
        return pr_auc
    
    def plot_metrics_comparison(self, metrics_dict):
        """Plot bar chart of all metrics"""
        print("📊 Generating metrics comparison...")
        
        # Filter metrics - exclude runtime/speed metrics that can be very large
        metrics_to_plot = {k: v for k, v in metrics_dict.items() 
                          if isinstance(v, (int, float)) and k not in ['optimal_threshold'] 
                          and 'runtime' not in k and 'samples_per_second' not in k 
                          and 'steps_per_second' not in k and 'epoch' not in k
                          and 'total_samples' not in k and 'correct_predictions' not in k
                          and 'incorrect_predictions' not in k}
        
        # Limit number of metrics to prevent image size issues
        if len(metrics_to_plot) > 15:
            # Keep only the most important metrics
            important_metrics = ['accuracy', 'f1', 'precision', 'recall', 'roc_auc', 'pr_auc', 'mcc',
                               'positive_f1', 'negative_f1', 'positive_precision', 'negative_precision',
                               'positive_recall', 'negative_recall']
            metrics_to_plot = {k: v for k, v in metrics_to_plot.items() if k in important_metrics}
        
        fig, ax = plt.subplots(figsize=(14, 7))
        
        colors = plt.cm.viridis(np.linspace(0, 1, len(metrics_to_plot)))
        bars = ax.bar(range(len(metrics_to_plot)), list(metrics_to_plot.values()), 
                     color=colors, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for i, (bar, value) in enumerate(zip(bars, metrics_to_plot.values())):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
        
        ax.set_xticks(range(len(metrics_to_plot)))
        ax.set_xticklabels([k.replace('_', ' ').title() for k in metrics_to_plot.keys()], 
                          rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Score', fontweight='bold', fontsize=12)
        ax.set_title('Model Performance Metrics Comparison', fontweight='bold', fontsize=14)
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout(pad=2.0)
        save_path = os.path.join(self.plots_dir, 'metrics_comparison.png')
        try:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ Saved: {save_path}")
        except ValueError as e:
            # If still too large, save at lower DPI
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✅ Saved (reduced DPI): {save_path}")
        plt.close()
    
    def generate_classification_report(self, y_true, y_pred, labels=['Negative', 'Positive']):
        """Generate detailed classification report"""
        print("📊 Generating classification report...")
        
        report = classification_report(y_true, y_pred, target_names=labels, 
                                      output_dict=True, zero_division=0)
        
        # Convert to DataFrame
        df_report = pd.DataFrame(report).transpose()
        
        # Save as CSV
        csv_path = os.path.join(self.reports_dir, 'classification_report.csv')
        df_report.to_csv(csv_path)
        print(f"✅ Saved CSV: {csv_path}")
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(12, 6))
        
        metrics_df = df_report.loc[labels, ['precision', 'recall', 'f1-score']]
        metrics_df.plot(kind='bar', ax=ax, color=['#2E86AB', '#A23B72', '#F18F01'], 
                       edgecolor='black', linewidth=1.5)
        
        ax.set_ylabel('Score', fontweight='bold', fontsize=12)
        ax.set_title('Classification Report - Per Class Metrics', fontweight='bold', fontsize=14)
        ax.set_ylim([0, 1.1])
        ax.legend(title='Metrics', title_fontsize=11, fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        plt.xticks(rotation=0)
        
        plt.tight_layout()
        save_path = os.path.join(self.plots_dir, 'classification_report.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved: {save_path}")
        
        return report
    
    def analyze_predictions(self, texts, y_true, y_pred, y_pred_proba, sample_size=50):
        """Analyze and save prediction samples"""
        print("📊 Analyzing prediction samples...")
        
        df = pd.DataFrame({
            'text': texts[:len(y_true)],
            'true_label': y_true,
            'predicted_label': y_pred,
            'confidence': y_pred_proba,
            'correct': y_true == y_pred
        })
        
        # Add sentiment labels
        df['true_sentiment'] = df['true_label'].map({0: 'Negative', 1: 'Positive'})
        df['predicted_sentiment'] = df['predicted_label'].map({0: 'Negative', 1: 'Positive'})
        
        # High confidence correct predictions
        correct_high_conf = df[df['correct'] & (df['confidence'] > 0.95)].head(sample_size)
        csv_path = os.path.join(self.reports_dir, 'correct_high_confidence.csv')
        correct_high_conf.to_csv(csv_path, index=False)
        
        # High confidence incorrect predictions (interesting cases)
        incorrect_high_conf = df[~df['correct'] & (df['confidence'] > 0.8)].head(sample_size)
        csv_path = os.path.join(self.reports_dir, 'incorrect_high_confidence.csv')
        incorrect_high_conf.to_csv(csv_path, index=False)
        
        # Low confidence predictions (uncertain)
        low_conf = df[df['confidence'] < 0.6].head(sample_size)
        csv_path = os.path.join(self.reports_dir, 'low_confidence_predictions.csv')
        low_conf.to_csv(csv_path, index=False)
        
        # Full predictions
        csv_path = os.path.join(self.reports_dir, 'all_predictions.csv')
        df.to_csv(csv_path, index=False)
        
        print(f"✅ Saved prediction analysis reports")
        
        # Plot confidence distribution
        self._plot_confidence_distribution(df)
    
    def _plot_confidence_distribution(self, df):
        """Plot confidence distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Overall confidence distribution
        axes[0].hist(df['confidence'], bins=50, color='#2E86AB', alpha=0.7, edgecolor='black')
        axes[0].axvline(df['confidence'].mean(), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {df["confidence"].mean():.3f}')
        axes[0].set_xlabel('Confidence Score', fontweight='bold')
        axes[0].set_ylabel('Frequency', fontweight='bold')
        axes[0].set_title('Confidence Score Distribution', fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Confidence by correctness
        correct_conf = df[df['correct']]['confidence']
        incorrect_conf = df[~df['correct']]['confidence']
        
        axes[1].hist([correct_conf, incorrect_conf], bins=30, 
                    label=['Correct', 'Incorrect'],
                    color=['#06A77D', '#C73E1D'], alpha=0.7, edgecolor='black')
        axes[1].set_xlabel('Confidence Score', fontweight='bold')
        axes[1].set_ylabel('Frequency', fontweight='bold')
        axes[1].set_title('Confidence Distribution by Correctness', fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.plots_dir, 'confidence_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✅ Saved: {save_path}")
    
    def save_metrics(self, metrics_dict):
        """Save all metrics to JSON"""
        print("Saving metrics...")
        
        # Convert numpy types to native Python types for JSON serialization
        clean_metrics = {}
        for key, value in metrics_dict.items():
            if hasattr(value, 'item'):  # Catch all numpy scalars
                clean_metrics[key] = value.item()
            elif isinstance(value, np.ndarray):
                clean_metrics[key] = value.tolist()
            elif isinstance(value, (np.integer, np.int32, np.int64)):
                clean_metrics[key] = int(value)
            elif isinstance(value, (np.floating, np.float32, np.float64)):
                clean_metrics[key] = float(value)
            else:
                clean_metrics[key] = value
        
        # Add timestamp
        clean_metrics['timestamp'] = datetime.now().isoformat()
        clean_metrics['model'] = 'DistilBERT'
        
        # Save to JSON
        json_path = os.path.join(self.reports_dir, 'metrics.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(clean_metrics, f, indent=4)
        
        print(f"Saved metrics: {json_path}")
        
        # Save to CSV for easy viewing
        df_metrics = pd.DataFrame([clean_metrics])
        csv_path = os.path.join(self.reports_dir, 'metrics.csv')
        df_metrics.to_csv(csv_path, index=False)
        print(f"Saved metrics CSV: {csv_path}")
        print(f"✅ Saved metrics CSV: {csv_path}")
    
    def generate_summary_report(self, metrics_dict):
        """Generate HTML summary report"""
        print("📄 Generating summary report...")
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Model Training Report - DistilBERT Sentiment Analysis</title>
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin: 40px;
                    background-color: #f5f5f5;
                }}
                .container {{
                    max-width: 1200px;
                    margin: 0 auto;
                    background-color: white;
                    padding: 30px;
                    border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                h1 {{
                    color: #2E86AB;
                    border-bottom: 3px solid #2E86AB;
                    padding-bottom: 10px;
                }}
                h2 {{
                    color: #A23B72;
                    margin-top: 30px;
                }}
                .metric {{
                    display: inline-block;
                    margin: 15px;
                    padding: 20px;
                    background-color: #f8f9fa;
                    border-left: 4px solid #2E86AB;
                    border-radius: 5px;
                    min-width: 200px;
                }}
                .metric-value {{
                    font-size: 32px;
                    font-weight: bold;
                    color: #2E86AB;
                }}
                .metric-label {{
                    font-size: 14px;
                    color: #666;
                    text-transform: uppercase;
                }}
                .status-good {{ color: #06A77D; }}
                .status-warning {{ color: #F18F01; }}
                .status-bad {{ color: #C73E1D; }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin: 20px 0;
                }}
                th, td {{
                    padding: 12px;
                    text-align: left;
                    border-bottom: 1px solid #ddd;
                }}
                th {{
                    background-color: #2E86AB;
                    color: white;
                }}
                tr:hover {{
                    background-color: #f5f5f5;
                }}
                .timestamp {{
                    color: #666;
                    font-size: 12px;
                    text-align: right;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🎭 Sentiment Analysis Model Training Report</h1>
                <p class="timestamp">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                
                <h2>📊 Key Performance Metrics</h2>
                <div>
                    <div class="metric">
                        <div class="metric-label">Accuracy</div>
                        <div class="metric-value">{metrics_dict.get('accuracy', 0):.2%}</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">F1 Score</div>
                        <div class="metric-value">{metrics_dict.get('f1', 0):.4f}</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">Precision</div>
                        <div class="metric-value">{metrics_dict.get('precision', 0):.4f}</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">Recall</div>
                        <div class="metric-value">{metrics_dict.get('recall', 0):.4f}</div>
                    </div>
                    <div class="metric">
                        <div class="metric-label">ROC AUC</div>
                        <div class="metric-value">{metrics_dict.get('roc_auc', 0):.4f}</div>
                    </div>
                </div>
                
                <h2>📈 All Metrics</h2>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                        <th>Status</th>
                    </tr>
        """
        
        # Add all metrics to table
        for key, value in sorted(metrics_dict.items()):
            if isinstance(value, (int, float)) and key not in ['timestamp']:
                status_class = 'status-good' if value > 0.9 else ('status-warning' if value > 0.8 else 'status-bad')
                html_content += f"""
                    <tr>
                        <td>{key.replace('_', ' ').title()}</td>
                        <td><strong>{value:.4f}</strong></td>
                        <td class="{status_class}">{'Excellent' if value > 0.9 else ('Good' if value > 0.8 else 'Fair')}</td>
                    </tr>
                """
        
        html_content += """
                </table>
                
                <h2>📂 Generated Files</h2>
                <ul>
                    <li><strong>Plots:</strong> training_curves.png, confusion_matrix.png, roc_curve.png, etc.</li>
                    <li><strong>Reports:</strong> classification_report.csv, metrics.json, prediction analysis CSVs</li>
                    <li><strong>Interactive:</strong> training_curves_interactive.html</li>
                </ul>
                
                <h2>ℹ️ Model Information</h2>
                <p><strong>Model:</strong> DistilBERT (distilbert-base-uncased)</p>
                <p><strong>Dataset:</strong> IMDb Movie Reviews</p>
                <p><strong>Task:</strong> Binary Sentiment Classification</p>
                
            </div>
        </body>
        </html>
        """
        
        html_path = os.path.join(self.reports_dir, 'summary_report.html')
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"✅ Saved HTML report: {html_path}")
        print(f"   Open in browser: file://{os.path.abspath(html_path)}")
