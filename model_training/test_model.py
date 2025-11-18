"""
Test the trained sentiment analysis model
Quick script to verify model works correctly
"""

import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

def load_model(model_path):
    """Load the trained model and tokenizer"""
    print(f"Loading model from {model_path}...")
    tokenizer = DistilBertTokenizer.from_pretrained(model_path)
    model = DistilBertForSequenceClassification.from_pretrained(model_path)
    model.eval()
    
    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    print(f"Model loaded successfully on {device}!")
    return tokenizer, model, device

def predict_sentiment(text, tokenizer, model, device):
    """Predict sentiment of given text"""
    # Tokenize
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
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence, predicted_class = torch.max(predictions, dim=1)
    
    sentiment = "Positive 😊" if predicted_class.item() == 1 else "Negative 😞"
    confidence_score = confidence.item() * 100
    
    return sentiment, confidence_score

def main():
    # Path to the trained model
    model_path = "models/distilbert-sentiment/final_model"
    
    try:
        # Load model
        tokenizer, model, device = load_model(model_path)
        
        # Test samples
        test_texts = [
            "This movie was absolutely amazing! I loved every minute of it.",
            "Terrible waste of time. Would not recommend to anyone.",
            "It was okay, nothing special but not bad either.",
            "Best film I've seen this year! Outstanding performances.",
            "Boring and predictable. Very disappointed.",
        ]
        
        print("\n" + "="*60)
        print("Testing Sentiment Predictions")
        print("="*60 + "\n")
        
        for i, text in enumerate(test_texts, 1):
            sentiment, confidence = predict_sentiment(text, tokenizer, model, device)
            print(f"Test {i}:")
            print(f"  Text: {text}")
            print(f"  Sentiment: {sentiment}")
            print(f"  Confidence: {confidence:.2f}%")
            print()
        
        # Interactive mode
        print("="*60)
        print("Interactive Mode - Type your own text (or 'quit' to exit)")
        print("="*60 + "\n")
        
        while True:
            user_input = input("Enter text: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break
            
            if not user_input:
                continue
            
            sentiment, confidence = predict_sentiment(user_input, tokenizer, model, device)
            print(f"  → Sentiment: {sentiment} (Confidence: {confidence:.2f}%)\n")
    
    except FileNotFoundError:
        print(f"\n❌ Error: Model not found at {model_path}")
        print("Please train the model first by running: python model_training/train.py")
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")

if __name__ == "__main__":
    main()
