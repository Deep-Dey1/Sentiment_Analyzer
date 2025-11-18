#!/bin/bash

echo "🎭 Real-Time Sentiment Analyzer - Quick Start"
echo "=============================================="
echo ""

# Check if venv exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python -m venv venv
    echo "✅ Virtual environment created!"
    echo ""
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/Scripts/activate 2>/dev/null || source venv/bin/activate
echo "✅ Virtual environment activated!"
echo ""

# Install dependencies
echo "📥 Installing dependencies..."
pip install -q --upgrade pip
pip install -q -r requirements.txt
echo "✅ Dependencies installed!"
echo ""

# Check GPU
echo "🔍 Checking GPU availability..."
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"CPU Only\"}')"
echo ""

# Start training
echo "🚀 Starting model training..."
echo "This will take approximately 30-45 minutes on GTX 1650"
echo ""
read -p "Press Enter to start training (or Ctrl+C to cancel)..."

cd model_training
python train.py

echo ""
echo "🎉 Training complete! Check the models/ folder for your trained model."
