"""
Step 3: Load the trained model and predict sentiment (used by api.py).

Quick test:
    python predict.py "My order is late and I am angry"
"""

import sys  # used to access command-line arguments passed to the script - e.g., sys.argv[1] is the first argument after the script name
import joblib # used to load the trained model and vectorizer from disk, not using pkl because joblib is more efficient for large numpy arrays

def load_model():
    model = joblib.load("ML/sentiment_model.pkl")   # load the trained sentiment model - used to predict sentiment of new complaints
    vectorizer = joblib.load("ML/tfidf_vectorizer.pkl") # load the TF-IDF vectorizer used during training - vectorizer transforms text into numerical features
    return model, vectorizer


def predict_sentiments(texts, model, vectorizer):
    text_vec = vectorizer.transform(texts)
    sentiments = model.predict(text_vec)
    confidences = model.predict_proba(text_vec).max(axis=1)
    return sentiments, confidences


def predict_sentiment(text, model, vectorizer):
    sentiments, confidences = predict_sentiments([text], model, vectorizer)
    return sentiments[0], confidences[0]


def main():
    if len(sys.argv) < 2: # check if at least one complaint text is provided as a command-line argument
        print('Usage: python predict.py "your complaint text"')
        return

    model, vectorizer = load_model() # load the trained sentiment model and TF-IDF vectorizer from disk
    for text in sys.argv[1:]: # iterate over all command-line arguments after the script name, treating each as a complaint text to predict sentiment for
        sentiment, confidence = predict_sentiment(text, model, vectorizer) # predict the sentiment and confidence for the current complaint text
        print(f"{text!r}\n  -> {sentiment} (confidence {confidence:.2%})")


if __name__ == "__main__":
    main()
