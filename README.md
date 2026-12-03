<<<<<<< HEAD
# Customer Complaint Sentiment Analysis

Classifies a customer complaint as **Positive**, **Neutral** or **Negative** using TF-IDF + Logistic Regression.

## Project Structure

```
Data/complaints_dataset.csv   generated dataset
ML/sentiment_model.pkl        trained model
ML/tfidf_vectorizer.pkl       trained vectorizer
data_generator.py             step 1 - create dataset
train.py                      step 2 - train and save model
predict.py                    step 3 - load model and predict (used by api.py)
api.py                        step 4 - web API (FastAPI)
app.py                        Streamlit user interface
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```powershell
python data_generator.py
python train.py
python predict.py "My refund is still pending and I am upset"
uvicorn api:app --reload      # then open http://127.0.0.1:8000/docs
streamlit run app.py          # open the local URL shown in the terminal
```

The Streamlit prediction shows sentiment and model confidence on one compact line,
with a confidence bar underneath and reduced page padding to fit laptop screens.

### Bulk CSV analysis

Open the **Bulk CSV analysis** tab for format guidance, Do's and Don'ts, and a
downloadable sample CSV. Upload a comma-separated **CSV UTF-8** file with a
lowercase `complaint` header, one English complaint per row:

```csv
complaint_id,complaint
1,"My order arrived late, and I am disappointed."
2,"Thank you for resolving my issue quickly."
```

- Maximum upload: **1,000 data rows**, **5 MB**, **2,000 characters per complaint**.
- Extra columns and original row order are preserved. Blank or overlong complaints
  remain in the results as skipped, with a reason; empty file lines are ignored.
- Empty or duplicate headers, inconsistent field counts, invalid CSV, and missing
  `complaint` headers produce an error before analysis.
- Do not upload `.xlsx` files or rename them to `.csv`. Export as CSV UTF-8.
  Spreadsheet export handles quoting for commas, line breaks, and double quotes.
- Remove unnecessary personal or confidential information before uploading.
- Click **Analyze CSV** to see a results table and sentiment counts, then
  **Download results CSV** to save the original columns plus `predicted_sentiment`,
  `model_confidence` (percentage), and `analysis_status`. These output column names
  are reserved and must not already exist in the uploaded file.
- Confidence is the model's estimated probability, not a guarantee of correctness.

Run the focused batch-processing and UI tests with:

```powershell
python -B -m unittest discover -s tests -v
```

## How the Model Works

A machine learning model cannot read text, it only understands numbers. So the work is split into two parts:

1. **TF-IDF** turns each complaint into a list of numbers.
2. **Logistic Regression** reads those numbers and decides the sentiment.

```mermaid
flowchart LR
    A["Complaint text"] --> B["TF-IDF Vectorizer<br/>text to numbers"]
    B --> C["Logistic Regression<br/>numbers to sentiment"]
    C --> D["Positive / Neutral / Negative<br/>+ confidence"]
```

### Part 1: TF-IDF (Term Frequency - Inverse Document Frequency)

TF-IDF gives every word a score that says **how important that word is to this complaint**.

| Part | Meaning | Effect |
|---|---|---|
| **TF** (Term Frequency) | How often a word appears in **this** complaint | Repeated words matter more |
| **IDF** (Inverse Document Frequency) | How **rare** the word is across **all** complaints | Words found everywhere (like "order") count less, rare words (like "furious") count more |
| **TF-IDF** | TF x IDF | High score = frequent here but rare elsewhere = important |

The formula used by scikit-learn:

$$\text{IDF}(word) = \ln\left(\frac{1 + N}{1 + df(word)}\right) + 1$$

- $N$ = total number of complaints
- $df(word)$ = number of complaints that contain the word

Each row is then scaled so its length is 1. This stops long complaints from getting bigger scores than short ones just because they have more words.

**Settings used in [train.py](train.py):**

| Setting | What it does |
|---|---|
| `lowercase=True` | "Angry" and "angry" become the same word |
| `stop_words="english"` | Removes filler words like "the", "is", "and". **Note:** this also removes "not", "no" and "nothing" |
| `ngram_range=(1, 2)` | Uses single words ("refund") and word pairs ("refund pending") |

**Learning the vocabulary.** During training, `fit_transform` builds a vocabulary of every word and word pair it sees, 489 of them in this dataset. Every complaint becomes a row of 489 numbers, one per vocabulary entry. Most of them are 0 because a complaint only uses a few words.

Example from training:

```
"I have complained three times about my internet connection and nothing happened"

  times internet        0.459   <- rare pair, high score
  connection happened   0.459
  complained            0.323
  internet              0.233   <- common word, low score
  ... all other 480 columns = 0
```

### Part 2: Logistic Regression

Logistic Regression is a classification model. It looks at the numbers and picks a class.

**Learning weights.** During training, it learns a **weight** for every vocabulary entry, separately for each sentiment:

| Word | Weight for Negative | Weight for Neutral | Weight for Positive |
|---|---|---|---|
| "terrible" | high (+) | low (-) | low (-) |
| "thank" | low (-) | low (-) | high (+) |
| "status" | low (-) | high (+) | low (-) |

*(Values above are illustrative. The real ones are learned from the data.)*

**Making a prediction.** For a new complaint it:

1. Calculates a score for each sentiment:

$$\text{score}(class) = \sum_{word} \big(\text{TF-IDF}(word) \times \text{weight}_{class}(word)\big) + \text{bias}_{class}$$

2. Turns the three scores into probabilities that add up to 100%, using the **softmax** function.
3. Returns the sentiment with the highest probability. That probability is the **confidence** shown by the API.

### The Link Between TF-IDF and Logistic Regression

TF-IDF and Logistic Regression are joined by the **vocabulary**:

- TF-IDF decides **which column belongs to which word**. For example, column 57 might be "terrible".
- Logistic Regression learns **one weight per column**. So weight 57 is "how much 'terrible' pushes towards each sentiment".
- In the score formula, each TF-IDF value is multiplied by the matching weight. A word only affects the result if it is **important in the complaint** (high TF-IDF) **and** **strongly linked to a sentiment** (big weight).

This is why **both** `.pkl` files are saved and loaded together:

| File | Contains |
|---|---|
| `ML/tfidf_vectorizer.pkl` | The vocabulary (word to column) and IDF values |
| `ML/sentiment_model.pkl` | The weights for each column and each sentiment |

If you load the model with a different vectorizer, the columns would no longer line up with the weights, and the predictions would be meaningless.

Also, a word the vectorizer never saw during training, such as "upset", has no column. It is simply ignored. To teach the model new words, add them to the data and retrain.

### Prediction Flow (what happens on `/predict`)

```mermaid
sequenceDiagram
    participant U as User
    participant API as api.py
    participant V as TF-IDF Vectorizer
    participant M as Logistic Regression
    U->>API: POST /predict {"text": "..."}
    API->>V: transform(text)
    V-->>API: row of 489 TF-IDF numbers
    API->>M: predict + predict_proba
    M-->>API: sentiment + probabilities
    API-->>U: {"sentiment": "Negative", "confidence": 0.93}
```
=======
# Customer-Complaint-Sentiment-Analyzer
Enter a customer complaint to see whether its sentiment is positive, neutral, or negative.
>>>>>>> 114aabd118e7e7c739f3383efbb5f0650218aae3
