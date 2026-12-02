# Lab 01: Machine Learning — Sentiment Analysis

## 1. Laboratory Session

- **Laboratory:** Lab 01 – Sentiment Analysis Using Traditional Machine Learning
- **Topic:** Text Preprocessing, Bag-of-Words (BOW), TF-IDF, and Traditional Machine Learning
- **Notebook:** [Lab01_Sentiment_Analysis.ipynb](./notebook/Lab01_Sentiment_Analysis.ipynb)
- **Dataset:** [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences) (local copy in [data/sentiment labelled sentences/](./data/sentiment%20labelled%20sentences/))

## 2. Objective

Practice fundamental Natural Language Processing (NLP) tasks by building an end-to-end sentiment classification pipeline using Pandas, NumPy, NLTK, Scikit-learn, Matplotlib, and Seaborn on labelled product, movie, and restaurant reviews.

## 3. Tasks and Implementation

All eight lab sheet tasks were implemented and executed in [Lab01_Sentiment_Analysis.ipynb](./notebook/Lab01_Sentiment_Analysis.ipynb):

1. **Download and Load the Dataset:** Loaded `amazon_cells_labelled.txt` (1,000), `imdb_labelled.txt` (1,000), and `yelp_labelled.txt` (1,000) using `quoting=3` so unmatched quotes in IMDb reviews are preserved, producing **3,000** balanced sentences (1,500 Negative `0`, 1,500 Positive `1`, 0 missing values), with an automatic UCI ZIP download fallback if the local folder is absent.
2. **Basic Text Preprocessing:** Implemented `clean_text()` to lowercase text, strip non-alphabetic characters (`[^a-zA-Z\s]`), collapse extra whitespace (`\s+`), create a `clean_text` column, and compare original vs. preprocessed text side-by-side.
3. **Exploratory Text Analysis:** Displayed sample positive and negative reviews, computed raw and stopword-filtered (`NLTK` / `ENGLISH_STOP_WORDS`) token frequencies using `Counter`, compared average word counts (~11.7 words per review for both classes), and plotted the top 15 words per sentiment class.
4. **Dataset Split:** Applied an 80/20 stratified split (`random_state=42`) yielding **2,400** training samples and **600** testing samples (50.0% positive in both sets).
5. **Feature Representation (BOW & TF-IDF):** Fitted `CountVectorizer()` (Bag-of-Words) and `TfidfVectorizer()` on `X_train` and transformed `X_test`, producing `(2400, 4645)` training and `(600, 4645)` testing feature matrices.
6. **Model Training:** Trained three traditional classifiers—`LogisticRegression(max_iter=1000)`, `LinearSVC`, and `MultinomialNB`—on both BOW and TF-IDF representations.
7. **Evaluation:** Computed Accuracy, Precision, Recall, and F1-Score across all six model-feature combinations, generated a classification report, and plotted a confusion matrix for the top-performing model.
8. **New Sentence Inference:** Implemented `predict_sentiment()` to clean, vectorize, and classify unseen sentences, including straightforward and negation examples.

## 4. Results and Evidence

### 4.1 Model Performance Comparison

| Features | Model | Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|---|---|
| **TF-IDF** | **Linear SVM** | **0.8250** | **0.8056** | **0.8567** | **0.8304** |
| TF-IDF | Logistic Regression | 0.8200 | 0.7981 | 0.8567 | 0.8264 |
| BOW | Linear SVM | 0.8167 | 0.7987 | 0.8467 | 0.8220 |
| TF-IDF | Multinomial NB | 0.8200 | 0.8158 | 0.8267 | 0.8212 |
| BOW | Logistic Regression | 0.8100 | 0.7906 | 0.8433 | 0.8161 |
| BOW | Multinomial NB | 0.8050 | 0.7961 | 0.8200 | 0.8079 |

### 4.2 Sample New Sentence Predictions (`Linear SVM (TF-IDF)`)

| Sentence | Prediction |
|---|---|
| `This phone is amazing and works perfectly` | Positive |
| `This product is excellent and I love it` | Positive |
| `The product is terrible and completely useless` | Negative |
| `It works perfectly` | Positive |
| `I am very disappointed with this purchase` | Negative |
| `The battery died after two days and customer support never replied.` | Negative |
| `Not bad at all, the food was actually very tasty!` | Negative *(unigram negation limitation)* |

### 4.3 Visual Evidence

Screenshots are taken from the executed notebook in VS Code (kernel: *Python (NLP TensorFlow)*, Python 3.11) and grouped by lab sheet task.

#### Environment Setup
![Libraries loaded](./screenshots/05-libraries-loaded.png)

*Figure 1: All required libraries imported successfully on the Python (NLP TensorFlow) kernel, with 198 NLTK English stopwords loaded.*

#### Task 1 — Download and Load the Dataset
![Dataset loaded](./screenshots/06-dataset-loaded.png)

*Figure 2: Amazon, IMDb, and Yelp files loaded as 1,000 rows each, combined into a 3,000-row dataset with no missing values and 1,500 sentences per class.*

![Sentiment Distribution](./screenshots/01-sentiment-distribution.png)

*Figure 3: Balanced sentiment distribution overall and across each review source.*

#### Task 2 — Basic Text Preprocessing
![Text preprocessing](./screenshots/07-text-preprocessing.png)

*Figure 4: The `clean_text()` function applied step by step (lowercase → remove punctuation → normalise whitespace), with original and cleaned text compared side by side.*

#### Task 3 — Exploratory Text Analysis
![Sample reviews](./screenshots/08-sample-reviews.png)

*Figure 5: Five random positive and five random negative reviews (`random_state=42`).*

![Word frequency](./screenshots/09-word-frequency.png)

*Figure 6: Most frequent words with and without stopwords, and average review length per class (~11.7 words for both).*

![Top Words Comparison](./screenshots/02-top-words-comparison.png)

*Figure 7: Top 15 non-stopword terms in positive vs. negative reviews.*

#### Task 4 — Dataset Split
![Train-test split](./screenshots/10-train-test-split.png)

*Figure 8: Stratified 80/20 split giving 2,400 training and 600 testing samples, both 50% positive.*

#### Task 5 — BOW and TF-IDF Representations
![BOW and TF-IDF shapes](./screenshots/11-bow-tfidf-shapes.png)

*Figure 9: `CountVectorizer` and `TfidfVectorizer` fitted on the training set only, producing (2400, 4645) training and (600, 4645) testing matrices.*

#### Task 6 — Model Training
![Model training results](./screenshots/12-model-training-results.png)

*Figure 10: Logistic Regression, Linear SVM, and Multinomial NB trained on both feature sets, with all six combinations ranked by F1-score.*

#### Task 7 — Evaluation
![Classification report](./screenshots/13-classification-report.png)

*Figure 11: Metric comparison chart, classification report, and confusion matrix for the best model, Linear SVM (TF-IDF).*

![Model Comparison](./screenshots/03-model-comparison.png)

*Figure 12: Accuracy, Precision, Recall, and F1-score across all six model and feature combinations.*

![Confusion Matrix](./screenshots/04-confusion-matrix.png)

*Figure 13: Confusion matrix for Linear SVM (TF-IDF): 238 true negatives, 257 true positives, 62 false positives, 43 false negatives.*

#### Task 8 — New Sentence Inference
![New sentence predictions](./screenshots/14-new-sentence-predictions.png)

*Figure 14: `predict_sentiment()` on unseen sentences. "Not bad at all, the food was actually very tasty!" is wrongly predicted Negative, which shows the unigram negation limitation.*

## 5. Observations

- **CSV Quoting in IMDb Data:** Using standard `pd.read_csv(..., sep="\t")` without `quoting=3` drops 252 IMDb lines due to unmatched quotation marks; passing `quoting=3` restores the complete 3,000-sentence balanced corpus.
- **Stopword Filtering in EDA:** Raw word counts are dominated by function words (`the`, `and`, `i`, `a`, `is`), though `not` stands out early. Filtering English stopwords clearly reveals sentiment-bearing terms (`great`, `good`, `best`, `love`, `excellent` vs. `bad`, `dont`, `waste`, `worst`).
- **TF-IDF vs. BOW:** Across every classifier tested, TF-IDF outperformed raw Bag-of-Words counts because inverse document frequency downweights ubiquitous words while emphasizing discriminative terms.
- **Unigram Limitation:** `Linear SVM (TF-IDF)` achieved 82.5% accuracy (0.8304 F1), yet misclassified `"Not bad at all, the food was actually very tasty!"` as Negative because unigram weights treat `"not"` and `"bad"` independently rather than as the negated bigram `"not bad"`.

## 6. Learning Outcomes

- Implemented a clean, reproducible NLP preprocessing pipeline (lowercasing, regex cleaning, whitespace normalization).
- Performed exploratory text analysis using `Counter`, stopword filtering, and Seaborn/Matplotlib visualizations.
- Applied `CountVectorizer` (BOW) and `TfidfVectorizer` without train-test data leakage.
- Trained, benchmarked, and evaluated `LogisticRegression`, `LinearSVC`, and `MultinomialNB` using Accuracy, Precision, Recall, F1-score, and confusion matrices.
- Observed practical limitations of unigram linear models on negation and multi-clause sentences.
