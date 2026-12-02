"""
Step 4: Serve the model as a web API using FastAPI.

Run:   uvicorn api:app --reload
Open:  http://127.0.0.1:8000/docs  to try it in the browser
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field # field is used to define constraints and metadata for model attributes

from predict import load_model, predict_sentiment

app = FastAPI(title="Customer Complaint Sentiment Analyzer")
model, vectorizer = load_model() # load the trained model and vectorizer for making predictions, here vectorizer is used to transform the input text into the format expected by the model


class Complaint(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000) # text of the complaint, must be between 1 and 2000 characters    

@app.get("/")
def home():
    return {"message": "Sentiment API is running. Go to /docs to try it."}


@app.post("/predict") # endpoint to predict sentiment of a complaint, post is used because we are sending data in the request body
def predict(complaint: Complaint):
    sentiment, confidence = predict_sentiment(complaint.text, model, vectorizer)
    return {
        "text": complaint.text,
        "sentiment": sentiment,
        "confidence": round(float(confidence), 4),
    }
