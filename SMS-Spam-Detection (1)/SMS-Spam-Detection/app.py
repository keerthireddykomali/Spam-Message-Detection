from flask import Flask, render_template, request
import joblib
import re
import os

app = Flask(__name__)

# Load model
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into', 'over', 'after', 'you', 'your', 'i', 'me', 'my', 'is', 'are', 'was', 'were', 'be', 'this', 'that'}
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    sms = request.form.get('sms', '').strip()
    if not sms:
        return render_template('index.html', prediction="Please enter a message!", probability=0, original_message=sms)
    
    cleaned = clean_text(sms)
    vectorized = vectorizer.transform([cleaned])
    
    pred = model.predict(vectorized)[0]
    proba = model.predict_proba(vectorized)[0]
    
    if pred == 1:
        result = "🚨 Spam Message"
        prob = round(proba[1] * 100, 2)
    else:
        result = "✅ Not Spam (Ham)"
        prob = round(proba[0] * 100, 2)
    
    return render_template('index.html', prediction=result, probability=prob, original_message=sms)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)