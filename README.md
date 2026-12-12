# NLP 2 — Text Feature Extraction & Emotion Classification

This project is a Jupyter Notebook walkthrough of common Natural Language Processing (NLP) feature-extraction techniques, followed by a text-emotion classification task.

## Project overview

The notebook covers:

1. **One-Hot Encoding** — introduces the idea of representing words numerically.
2. **Bag of Words (BoW)** — builds a vocabulary and represents each document using word counts.
3. **N-grams** — demonstrates bigram features with `CountVectorizer(ngram_range=(2, 2))`.
4. **TF-IDF** — converts text into weighted numerical features using term frequency and inverse document frequency.
5. **Emotion classification** — splits labelled text into training and test sets, vectorizes the text, and trains classifiers.

## Models and results recorded in the notebook

The notebook uses `MultinomialNB` with BoW features, `MultinomialNB` with TF-IDF features, and `LogisticRegression` with TF-IDF features.

The notebook's saved outputs show these accuracy values:

| Model / features | Recorded accuracy |
|---|---:|
| Multinomial Naive Bayes + Bag of Words | 0.768125 (76.81%) |
| Multinomial Naive Bayes + TF-IDF | 0.6609375 (66.09%) |
| Logistic Regression + TF-IDF | 0.8628125 (86.28%) |

These are the values saved in the notebook outputs; results may vary if the dataset, preprocessing, split, or library versions change.

## Repository structure

```text
.
├── NLP2.ipynb
├── processed_train.txt   # Required input dataset (not included in this upload)
└── README.md
```

Keep `processed_train.txt` in the same directory as the notebook, or update the dataset path in the loading cell.

## Dataset format

The notebook loads the dataset using:

```python
df1 = pd.read_csv(
    "processed_train.txt",
    sep=";",
    header=None,
    names=["text", "emotion"]
)
```

The expected file is semicolon-separated and has two fields per row:

- `text`: the text sample to classify
- `emotion`: its emotion label

The notebook's displayed sample contains integer emotion labels. The dataset itself was not included with the uploaded notebook, so its complete label mapping and class definitions are not documented here.

## Requirements

Install the main Python dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn jupyter
```

## How to run

1. Clone or download this repository.
2. Put `processed_train.txt` beside `NLP2.ipynb`.
3. Install the dependencies listed above.
4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open `NLP2.ipynb` and run the cells from top to bottom.

## Important notebook correction

In the TF-IDF classification section, the training matrix must be fitted before transforming the test data. Use:

```python
tfidf_vectorizer = TfidfVectorizer()

X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

nb2_model = MultinomialNB()
nb2_model.fit(X_train_tfidf, y_train)

pred_tfidf = nb2_model.predict(X_test_tfidf)
print(accuracy_score(y_test, pred_tfidf))
```

This ensures the vectorizer learns its vocabulary and IDF weights from the training set only, then applies the same transformation to the test set.

Also, when creating BoW features from the dataset, pass the text column rather than the entire DataFrame:

```python
X = vectorizer.fit_transform(df1["text"])
```

## Notes

- The notebook is an educational experiment and a starting point for text classification.
- The saved accuracy scores are not a guarantee of performance on new or unseen data.
- The notebook mentions Word2Vec and BERT/Transformers in its feature-extraction overview, but the uploaded notebook does not contain implementations of those methods.
