# 🎭 Real-Time Sentiment Analyzer

A professional, real-time sentiment analysis application powered by DistilBERT with a modern chat interface. Built with Flask, PyTorch, and custom CSS animations.

![Accuracy](https://img.shields.io/badge/Accuracy-87.6%25-success)
![F1 Score](https://img.shields.io/badge/F1--Score-0.8771-blue)
![Model](https://img.shields.io/badge/Model-DistilBERT-orange)
![Framework](https://img.shields.io/badge/Framework-Flask-lightgrey)

## ✨ Features

- **🤖 Advanced NLP Model**: Fine-tuned DistilBERT with 87.6% accuracy on IMDb dataset
- **⚡ Real-time Analysis**: Instant sentiment prediction with confidence scores
- **💬 Chat Interface**: Modern, interactive chat-style UI for seamless interaction
- **📊 Comprehensive Analytics**: 20+ metrics, 9 visualizations, multiple report formats
- **🎨 Beautiful UI**: Animated gradients, glassmorphism effects, smooth transitions
- **📱 Responsive Design**: Works perfectly on desktop, tablet, and mobile
- **💾 History Tracking**: LocalStorage-based chat history and statistics
- **🚀 GPU Accelerated**: Optimized for CUDA with mixed precision training

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.8+
CUDA-capable GPU (recommended, 4GB+ VRAM)
8GB+ RAM
```

### Running the Application

```bash
# Navigate to app directory
cd app

# Install dependencies (if not already installed)
pip install -r requirements.txt

# Start Flask server
python app.py
```

The application will be available at:
- **Local**: http://127.0.0.1:5000
- **Network**: http://192.168.50.58:5000

## 💻 Usage

### Web Interface

1. **Landing Page** (`/`)
   - Overview of features and capabilities
   - Model performance statistics
   - Click "Try It Now" to start analyzing

2. **Chat Interface** (`/chat`)
   - Type text in the input box (up to 500 characters)
   - Click send or press Enter to analyze
   - View sentiment (Positive/Negative) with confidence score
   - Access history in sidebar

### API Endpoints

#### Predict Sentiment
```bash
POST /api/predict
Content-Type: application/json

{
  "text": "This movie was absolutely fantastic!"
}

Response:
{
  "sentiment": "Positive",
  "confidence": 0.9876,
  "probabilities": {
    "positive": 0.9876,
    "negative": 0.0124
  }
}
```

#### Health Check
```bash
GET /api/health

Response:
{
  "status": "healthy",
  "model": "distilbert-sentiment",
  "device": "cuda"
}
```

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | 87.64% |
| **F1 Score** | 0.8771 |
| **Precision** | 0.8724 |
| **Recall** | 0.8818 |
| **MCC** | 0.7529 |
| **ROC AUC** | 0.9481 |

### Training Details
- **Model**: DistilBERT-base-uncased (66M parameters)
- **Dataset**: IMDb Movie Reviews (50,000 samples)
- **Training Time**: ~2.5 hours on GTX 1650
- **Optimization**: FP16 mixed precision, batch size 16

## 📁 Project Structure

```
sentimentAnalyzer/
├── model_training/          # Model training scripts and utilities
│   ├── train.py            # Main training script
│   ├── analyzer.py         # Comprehensive analysis module
│   ├── analyze_model.py    # Standalone analysis script
│   └── test_model.py       # Interactive model testing
├── app/                    # Application code (Phase 2)
├── configs/                # Configuration files
│   └── training_config.yaml
├── models/                 # Saved models (created during training)
│   └── distilbert-sentiment/
│       ├── final_model/    # Trained model files
│       └── analysis/       # 📊 Complete analysis outputs
│           ├── plots/      # All visualizations
│           └── reports/    # Metrics and reports
├── data/                   # Data cache (auto-created)
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── ANALYSIS_GUIDE.md      # 📊 Detailed analysis documentation
└── SETUP_COMPLETE.md      # Quick start guide
```

## 🚀 Phase 1: Model Training

### Prerequisites

- Python 3.8+
- NVIDIA GPU (GTX 1650 or better) with CUDA support
- At least 8GB RAM
- 5GB free disk space

### Setup

1. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Verify GPU availability** (optional):
```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Training the Model

1. **Navigate to the training directory**:
```bash
cd model_training
```

2. **Run the training script**:
```bash
python train.py
```

### Training Configuration

The training is optimized for your GTX 1650 (4GB VRAM):
- **Model**: DistilBERT (66M parameters - lightweight & fast)
- **Dataset**: IMDb (50k movie reviews)
- **Batch Size**: 16 (optimized for 4GB VRAM)
- **Mixed Precision**: FP16 enabled (faster training)
- **Epochs**: 3 (typically achieves ~93% accuracy)
- **Training Time**: ~30-45 minutes on GTX 1650

You can modify these settings in `configs/training_config.yaml`.

### What Happens During Training

1. Downloads the IMDb dataset and model (~80MB)
2. Loads pre-trained DistilBERT model
3. Tokenizes all text samples
4. Fine-tunes the model for sentiment classification
5. Evaluates on test set
6. **📊 Generates comprehensive analysis** (NEW!)
   - 10+ visualizations (training curves, confusion matrix, ROC curve, etc.)
   - 20+ performance metrics
   - Prediction analysis reports
   - Interactive HTML dashboard
7. Saves the trained model to `models/distilbert-sentiment/final_model/`
8. Saves all analysis to `models/distilbert-sentiment/analysis/`

### Expected Results

- **Accuracy**: ~92-93%
- **F1-Score**: ~0.92
- **ROC-AUC**: ~0.97+
- **Model Size**: ~250MB

### 📊 Analysis & Visualizations

After training, you'll get:
- **Training curves** (loss, accuracy, learning rate)
- **Confusion matrix** (normalized & raw)
- **ROC curve** with optimal threshold
- **Precision-Recall curve**
- **Classification report** (per-class metrics)
- **Confidence distribution** analysis
- **Prediction samples** (correct, incorrect, uncertain)
- **Interactive HTML dashboard** 🌐
- **All metrics in JSON/CSV** for further analysis

📖 **See [ANALYSIS_GUIDE.md](ANALYSIS_GUIDE.md) for complete details!**

### Monitoring Training

The script logs progress including:
- Loss values
- Validation accuracy
- Training speed (samples/sec)
- GPU memory usage

### Troubleshooting

**Out of Memory Error**:
- Reduce `batch_size` in `configs/training_config.yaml` (try 8 or 12)
- Disable FP16 by setting `fp16: false`

**Slow Training**:
- Ensure GPU is being used (check logs)
- Close other GPU-intensive applications
- Update GPU drivers

**Import Errors**:
- Reinstall dependencies: `pip install -r requirements.txt --upgrade`

## 🎯 Next Steps (Phase 2)

After training completes, we'll build:
1. Real-time chat interface using Gradio
2. Sentiment prediction pipeline
3. Visual feedback for sentiment scores
4. Deployment options

**Viewing Your Results:**
```bash
# After training, open the HTML report
# Path will be printed at the end of training
# Example: models/distilbert-sentiment/analysis/reports/summary_report.html
```

Or re-run analysis anytime:
```bash
cd model_training
python analyze_model.py
```

## 📊 Dataset Information

**IMDb Movie Reviews**:
- 25,000 training reviews
- 25,000 test reviews
- Binary classification (Positive/Negative)
- Average review length: ~250 words

## 💡 Tips

- First training run downloads the dataset and model (may take time)
- Subsequent runs are faster as data is cached
- The model trains faster than traditional BERT (DistilBERT is 60% faster)
- Training progress is saved every 1000 steps

## 📝 Model Details

**DistilBERT** is chosen because:
- ✅ 40% smaller than BERT
- ✅ 60% faster inference
- ✅ Retains 97% of BERT's performance
- ✅ Perfect for real-time applications
- ✅ Fits well on GTX 1650

## 🔧 Advanced Configuration

Edit `configs/training_config.yaml` to customize:
- Learning rate
- Number of epochs
- Batch size
- Model architecture
- Early stopping parameters

## 📚 Resources

- [DistilBERT Paper](https://arxiv.org/abs/1910.01108)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [IMDb Dataset](https://huggingface.co/datasets/imdb)

## 🐛 Support

If you encounter issues:
1. Check the troubleshooting section
2. Verify all dependencies are installed
3. Ensure CUDA is properly configured

---

**Status**: Phase 1 (Model Training) ✅  
**Next**: Phase 2 (Application Development) 🔜
