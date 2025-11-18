"""
Professional Sentiment Analyzer Web Application
Flask backend with REST API for sentiment predictions
"""

import os
import torch
from flask import Flask, render_template, request, jsonify
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None

def load_model():
    """Load the trained sentiment analysis model"""
    global model, tokenizer, device
    
    model_path = os.path.join(os.path.dirname(__file__), 
                             '..', 'model_training', 'models', 
                             'distilbert-sentiment', 'final_model')
    
    logger.info(f"Loading model from {model_path}")
    
    try:
        # Load tokenizer and model
        tokenizer = DistilBertTokenizer.from_pretrained(model_path)
        model = DistilBertForSequenceClassification.from_pretrained(model_path)
        
        # Set device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
        model.eval()
        
        logger.info(f"Model loaded successfully on {device}")
        return True
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return False

def predict_sentiment(text):
    """
    Predict sentiment for given text
    
    Args:
        text (str): Input text to analyze
        
    Returns:
        dict: Prediction results with sentiment, confidence, and probabilities
    """
    if not text or not text.strip():
        return {
            'error': 'Please provide some text to analyze',
            'sentiment': None,
            'confidence': 0
        }
    
    try:
        # Tokenize input
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        
        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
            confidence, predicted_class = torch.max(probabilities, dim=1)
        
        # Get probabilities for both classes
        neg_prob = probabilities[0][0].item()
        pos_prob = probabilities[0][1].item()
        
        # Determine sentiment
        sentiment = "positive" if predicted_class.item() == 1 else "negative"
        confidence_score = confidence.item()
        
        # Determine sentiment strength
        if confidence_score > 0.95:
            strength = "very strong"
        elif confidence_score > 0.85:
            strength = "strong"
        elif confidence_score > 0.70:
            strength = "moderate"
        else:
            strength = "weak"
        
        return {
            'sentiment': sentiment,
            'confidence': round(confidence_score * 100, 2),
            'strength': strength,
            'probabilities': {
                'negative': round(neg_prob * 100, 2),
                'positive': round(pos_prob * 100, 2)
            },
            'text_length': len(text),
            'word_count': len(text.split())
        }
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return {
            'error': f'Error analyzing text: {str(e)}',
            'sentiment': None,
            'confidence': 0
        }

# Routes
@app.route('/')
def index():
    """Landing page"""
    return render_template('index.html')

@app.route('/chat')
def chat():
    """Chat interface page"""
    return render_template('chat.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for sentiment prediction"""
    data = request.get_json()
    
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400
    
    text = data['text']
    result = predict_sentiment(text)
    
    return jsonify(result)

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device) if device else 'not loaded'
    })

@app.errorhandler(404)
def not_found(e):
    """404 error handler"""
    return render_template('404.html'), 404

@app.errorhandler(500)
def server_error(e):
    """500 error handler"""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    # Load model on startup
    if load_model():
        logger.info("Starting Flask server...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        logger.error("Failed to load model. Server not started.")
