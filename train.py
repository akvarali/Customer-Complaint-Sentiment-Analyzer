"""
Step 2: Train a sentiment model using TF-IDF + Logistic Regression.

Input:  Data/complaints_dataset.csv
Output: ML/sentiment_model.pkl and ML/tfidf_vectorizer.pkl
Run:    python train.py
"""

import os
import joblib # joblib is used to save and load the trained model and vectorizer efficiently
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer # TF-IDF converts text into numerical features based on word importance- tf = term frequency, idf = inverse document frequency
from sklearn.linear_model import LogisticRegression # Logistic Regression is a simple yet effective linear model for classification tasks, predicts probability of each class and chooses the class with highest probability
from sklearn.metrics import accuracy_score, classification_report # accuracy_score computes the fraction of correctly classified complaints, classification_report shows precision, recall, f1-score for each class
from sklearn.model_selection import train_test_split # splits the dataset into training and testing sets, maintaining the class distribution if stratify is used

def main():
    # 1. Load data
    df = pd.read_csv("Data/complaints_dataset.csv") # load the complaints dataset into a pandas DataFrame
    print(f"Loaded {len(df)} complaints") # print the number of complaints loaded from the dataset

    # 2. Split into train (80%) and test (20%) - stratify used to maintain class distribution like in the original dataset, so that both sets have similar proportions of each sentiment class
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )

    # 3. Convert text into numbers using TF-IDF - Term Frequency-Inverse Document Frequency
    #    TF  = how often a word appears in one complaint
    #    IDF = how rare the word is across all complaints (rare words get a higher weight)
    #    TF-IDF = TF x IDF -> common words like "my" score low, meaningful words like "angry" score high
    vectorizer = TfidfVectorizer(
        lowercase=True,         # "Angry" and "angry" are treated as the same word
        stop_words="english",   # drop filler words like "the", "is", "and"
        ngram_range=(1, 2),     # use single words ("refund") and word pairs ("refund pending")
    )
    X_train_vec = vectorizer.fit_transform(X_train)  # fit = learn the vocabulary from training data only - fit_transform both fits and transforms the training data
    X_test_vec = vectorizer.transform(X_test)        # reuse the same vocabulary, so test data stays unseen - transform only transforms the data without learning a new vocabulary

    # Each complaint is now a row of numbers, one column per word/word-pair in the vocabulary
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)} words/word-pairs")
    print(f"Training matrix shape: {X_train_vec.shape} (complaints x features)")
    print(f"Sample features: {list(vectorizer.get_feature_names_out()[:10])}")

    # Show the TF-IDF scores for the first training complaint
    first = X_train_vec[0]  # get the TF-IDF vector for the first training complaint, e.g., a sparse row of numbers representing word importance
    words = vectorizer.get_feature_names_out()[first.indices]   # get the actual words corresponding to the non-zero TF-IDF scores in the first complaint, so we can see which words contributed to the TF-IDF vector
    print(f"\nExample: {X_train.iloc[0]!r}")
    for word, score in sorted(zip(words, first.data), key=lambda x: -x[1]): # sort words by their TF-IDF score in descending order, so the most important words appear first. Here lambda x: -x[1] means we sort by the negative of the score, effectively sorting in descending order
        print(f"  {word:<25} {score:.3f}")

    # 4. Train the model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # 5. Evaluate
    y_pred = model.predict(X_test_vec)
    print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.2%}\n")
    print(classification_report(y_test, y_pred))

    # 6. Save model and vectorizer
    os.makedirs("ML", exist_ok=True)
    joblib.dump(model, "ML/sentiment_model.pkl")
    joblib.dump(vectorizer, "ML/tfidf_vectorizer.pkl")
    print("Model saved to ML/sentiment_model.pkl")
    print("Vectorizer saved to ML/tfidf_vectorizer.pkl")

if __name__ == "__main__":
    main()
