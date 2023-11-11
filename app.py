# Import necessary libraries
from flask import Flask, render_template, request
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder
import re
from textblob import TextBlob
import os

app = Flask(__name__)

# Load the pre-trained model and label encoder
model = joblib.load('project_domain_model.pkl')  # Replace with the actual path to your saved model
encoder = joblib.load('label_encoder.pkl')  # Replace with the actual path to your saved label encoder

# Function to clean text
def clean_text(text):
    if isinstance(text, str):
        # Remove non-alphanumeric characters and convert to lowercase
        cleaned_text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
        return cleaned_text
    else:
        # If the input is not a string, return an empty string or handle it accordingly
        return ''


# Function to calculate sentiment polarity using TextBlob
def polarity_txt(text):
    return TextBlob(text).sentiment[0]

# Function to calculate sentiment subjectivity using TextBlob
def subj_txt(text):
    return TextBlob(text).sentiment[1]

# Function to predict domain
def predict_domain(title):
    # Perform pre-processing on the input title
    processed_title = clean_text(title)

    # Create a DataFrame with the processed title
    input_data = pd.DataFrame({
        'text': [title],
        'polarity': [polarity_txt(processed_title)],
        'subjectivity': [subj_txt(title)],
        'len': [len(processed_title)]
    })

    # Predict the domain
    predicted_domain = encoder.inverse_transform(model.predict(input_data['text'].to_list()))[0]

    return predicted_domain

# Route for the home page
@app.route('/')
def home():
    return render_template('index.html')

# Route to handle the form submission for predicting a single title
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        title = request.form['title']
        predicted_domain = predict_domain(title)
        return render_template('index.html', title=title, predicted_domain=predicted_domain)

# Route to handle the form submission for uploading a CSV file
@app.route('/upload', methods=['POST'])
def upload():
    if request.method == 'POST':
        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error='No file selected')

        # Save the uploaded file
        file_path = os.path.join('uploads', file.filename)
        file.save(file_path)

        # Read the CSV file
        df = pd.read_csv(file_path)

        # Pre-processing
        df['text'] = df['Title'].apply(clean_text)
        df['polarity'] = df['text'].apply(polarity_txt)
        df['subjectivity'] = df['text'].apply(subj_txt)
        df['len'] = df['text'].apply(lambda x: len(x))

        # Label Encoding
        X = df[['text', 'polarity', 'subjectivity', 'len']]
        
        # Predict domains
        predicted_domains = model.predict(X['text'].to_list())
        predicted_domain_labels = encoder.inverse_transform(predicted_domains)
        
        # Add the predicted domains to the DataFrame
        df['predicted_domain'] = predicted_domain_labels

        # Display the result DataFrame
        result_html = df[['Title', 'predicted_domain']].to_html(classes='table table-striped')

        return render_template('index.html', result_df=result_html)

if __name__ == '__main__':
    app.run(debug=True)