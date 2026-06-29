from flask import Flask, render_template, request, jsonify
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import nltk

nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

app = Flask(__name__)

class BugSeverityPredictor:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.label_encoder = None
        
    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-z\s]', '', text)
        tokens = word_tokenize(text)
        stop_words = set(stopwords.words('english'))
        tokens = [word for word in tokens if word not in stop_words]
        return ' '.join(tokens)
    
    def load_and_prepare_data(self):
        data = {
            'bug_description': [
                'Application crashes when user tries to login',
                'Typo in button label on home page',
                'Database connection fails during peak hours',
                'Minor formatting issue in sidebar',
                'System unable to process large file uploads',
                'Dropdown menu not aligned properly',
                'User cannot reset password',
                'Color scheme looks off in dark mode',
                'API endpoint returns 500 error randomly',
                'Text truncation in mobile view',
                'Memory leak detected in background service',
                'Invalid email validation regex',
                'Page loads very slowly under load'
            ],
            'severity': [
                'HIGH', 'LOW', 'HIGH', 'LOW', 'HIGH', 'LOW',
                'MEDIUM', 'LOW', 'HIGH', 'MEDIUM', 'HIGH', 'MEDIUM', 'MEDIUM'
            ]
        }
        df = pd.DataFrame(data)
        df['cleaned_description'] = df['bug_description'].apply(self.preprocess_text)
        return df
    
    def train(self, df):
        self.vectorizer = TfidfVectorizer(max_features=50)
        X = self.vectorizer.fit_transform(df['cleaned_description'])
        
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(df['severity'])
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)
    
    def predict(self, bug_description):
        cleaned = self.preprocess_text(bug_description)
        features = self.vectorizer.transform([cleaned])
        
        prediction = self.model.predict(features)[0]
        confidence = self.model.predict_proba(features).max()
        severity = self.label_encoder.inverse_transform([prediction])[0]
        
        return severity, confidence * 100

# Initialize model
predictor = BugSeverityPredictor()
df = predictor.load_and_prepare_data()
predictor.train(df)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    bug_description = data.get('bug_description', '')
    
    if not bug_description.strip():
        return jsonify({'error': 'Please enter a bug description'}), 400
    
    severity, confidence = predictor.predict(bug_description)
    
    return jsonify({
        'severity': severity,
        'confidence': round(confidence, 1)
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)