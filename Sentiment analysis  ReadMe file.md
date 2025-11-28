# Sentiment Analysis using TF-IDF & Logistic Regression

## Project Overview

This project performs **sentiment analysis** on customer queries using
**TF-IDF vectorization** and **Logistic Regression**. It can classify
text as **positive, negative, or neutral**.

## Features

-   Clean and preprocess text data
-   Convert text to TF-IDF vectors (supports unigrams and bigrams)
-   Train a **Logistic Regression** classifier
-   Evaluate model performance using accuracy and classification report
-   Predict sentiment of new input text

## Dataset

The dataset should be a CSV file with at least two columns: - `text` :
the customer query text - `sentiment` : target sentiment label
(`positive`, `negative`, or `neutral`)

## Installation

    pip install pandas scikit-learn

## Usage

### 1. Load dataset:

``` python
df = pd.read_csv("customer_queries.csv")
```

### 2. Clean text and prepare data:

``` python
df['clean_text'] = df['text'].apply(clean_text)
X = df['clean_text']
y = df['sentiment']
```

### 3. Split data and vectorize:

``` python
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)
```

### 4. Train model:

``` python
model = LogisticRegression(max_iter=200)
model.fit(X_train_vec, y_train)
```

### 5. Evaluate model:

``` python
y_pred = model.predict(X_test_vec)
print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
```

### 6. Predict sentiment:

``` python
predict_sentiment("I am really unhappy with the service")
```

## Example Output

    Sample Text: "I am really unhappy with the service"
    Predicted Sentiment: negative

## Notes

-   You can increase `max_features` in `TfidfVectorizer` for larger
    datasets.
-   Experiment with `ngram_range` to capture more context.
