# SMS Spam Detection Web App

**Improved version** with better training data (includes your example spam message).

## Quick Start
```bash
cd SMS-Spam-Detection
pip install -r requirements.txt
python train_model.py   # retrain if desired
python app.py
```

Visit: http://127.0.0.1:5000

**Test message**: "Congratulations! You won an iphone. Click the link below to get it" → Should detect as **Spam**.

## Files
- `spam.csv` – Training data (expanded)
- `train_model.py` – Training script
- `app.py` – Flask web app
- `model.pkl` / `vectorizer.pkl` – Saved model

Enjoy! For production, use the full UCI dataset.