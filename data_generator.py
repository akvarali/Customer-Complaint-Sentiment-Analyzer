"""
Step 1: Generate a sample dataset of customer complaints with sentiment labels.

Output: Data/complaints_dataset.csv  (columns: text, sentiment)
Run:    python data_generator.py
"""

import os # for creating directories and handling file paths
import random # for generating random choices

import pandas as pd

random.seed(42)  # same data every time we run, ensures reproducibility

PRODUCTS = ["order", "delivery", "credit card", "mobile app", "internet connection",
            "refund", "account", "bill", "customer service", "product"]

# Sentence templates for each sentiment. "{p}" is replaced with a product. Here storing templates for Negative, Neutral, and Positive sentiments.
# Each sentiment has a list of sentence templates that will be used to generate synthetic complaints.
TEMPLATES = {
    "Negative": [
        "I am very disappointed with my {p}",
        "My {p} is terrible and nobody is helping me",
        "Worst experience ever with the {p}",
        "I am angry, the {p} has been broken for a week",
        "The {p} is a complete disaster, I want my money back",
        "Horrible service, my {p} issue is still not resolved",
        "I have complained three times about my {p} and nothing happened",
        "Very poor quality {p}, totally unacceptable",
        "I was charged twice and the {p} team ignored me",
        "Frustrated with the slow response about my {p}",
    ],
    "Neutral": [
        "I would like to know the status of my {p}",
        "Can you please update me about my {p}",
        "I need some information regarding my {p}",
        "Please check my {p} details and let me know",
        "I want to change the address linked to my {p}",
        "How long does it usually take to process the {p}",
        "I have a question about my {p}",
        "Kindly share the next steps for my {p}",
        "Is there any update on the {p} request",
        "I am writing regarding my recent {p}",
    ],
    "Positive": [
        "Thank you, my {p} issue was resolved quickly",
        "Great support, the {p} problem is fixed now",
        "I am happy with how you handled my {p}",
        "The team was very helpful with my {p}",
        "Excellent service, my {p} works perfectly now",
        "Thanks for the fast response about my {p}",
        "I appreciate the quick solution for my {p}",
        "Very satisfied with the {p} support",
        "Amazing help, the {p} was sorted in minutes",
        "Good job, the {p} issue is closed and I am pleased",
    ],
}

ROWS_PER_SENTIMENT = 500 # number of rows to generate for each sentiment


def generate_data():
    rows = [] # list to store generated rows, Here we will append each generated text with its sentiment. why list? because we want to collect all rows before creating the DataFrame

    # iterate over each sentiment and its corresponding templates to generate rows. here sentiment is the key and templates is the list of sentence templates for that sentiment
    for sentiment, templates in TEMPLATES.items(): 
        for _ in range(ROWS_PER_SENTIMENT): # read it as "for each sentiment, generate ROWS_PER_SENTIMENT number of rows" - 
            text = random.choice(templates).format(p=random.choice(PRODUCTS)) # select a random template and replace {p} with a random product, format it with the chosen product
            rows.append({"text": text, "sentiment": sentiment})

    df = pd.DataFrame(rows).sample(frac=1, random_state=42)  # shuffle rows, frac=1 means return all rows in random order, random_state=42 ensures reproducibility
    return df


def main():
    os.makedirs("Data", exist_ok=True)
    df = generate_data()
    df.to_csv("Data/complaints_dataset.csv", index=False)
    print(f"Saved {len(df)} rows to Data/complaints_dataset.csv")
    print(df["sentiment"].value_counts())


if __name__ == "__main__":
    main()
