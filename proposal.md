# NLP Project Proposal: How Review Length Affects Sentiment Classification Models

**Group Members:** Bruce Chen, Lingyue Hao, and Patrick Zhu  
**Track:** Basic Track  
**Dataset:** [IMDb Large Movie Review Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) (50,000 binary-labeled movie reviews: 25,000 train / 25,000 test)

## Project Overview
This project investigates how input text length affects the performance of different Natural Language Processing (NLP) architectures in binary sentiment classification. Following the Basic track, we use an established benchmark dataset to focus on controlled model comparisons and systematic error analysis rather than custom data collection.

## Methodology & Experimental Design
* **Models Compared:**
  * **Baseline:** Logistic Regression trained on TF-IDF features.
  * **Sequential Neural Networks:** Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) networks trained with word embeddings to capture word order and long-range dependencies.
* **Length-Stratified Evaluation:** Reviews will be partitioned into **short**, **medium**, and **long** buckets based on word count (`review_length`) to measure whether recurrent architectures maintain stronger performance on longer texts compared to linear bag-of-words baselines.
* **Truncation Experiments:** We will evaluate models across varying maximum input sequence lengths (128, 256, and 512 tokens) to quantify how truncating longer reviews impacts classification accuracy.
* **Metrics & Error Analysis:** Models will be evaluated using **Accuracy**, **F1-Score**, and **Confusion Matrices**, paired with qualitative error analysis on misclassified long-form reviews.

---

# Brainstorming

## Project Idea 1: Sentiment Classification of Airline Tweets

### Overview
This project classifies US airline tweets into positive, negative, or neutral sentiment. Because airlines receive high volumes of public feedback on Twitter, an automated classification model can help customer-service teams triage and prioritize actionable complaints. Following a **Basic track** approach, this project uses an existing benchmark dataset to focus on model architecture comparison and error analysis rather than data collection.

### Dataset
* **Source:** [Twitter US Airline Sentiment](https://www.kaggle.com/crowdflower/twitter-airline-sentiment) (CrowdFlower / Figure Eight)
* **Size & Scope:** ~14,600 tweets collected in February 2015 across six major US airlines (American, Delta, Southwest, United, US Airways, and Virgin America).
* **Key Features:** `text`, `airline_sentiment` (target label), `airline_sentiment_confidence`, `negative_reason` (for negative tweets), and `airline`.

### Methodology & Evaluation
1. **Baseline Models:** TF-IDF features paired with Logistic Regression and Multinomial Naive Bayes.
2. **Model Comparison:** Train a lightweight Multi-Layer Perceptron (MLP) on TF-IDF features or averaged word embeddings to compare non-linear representations against linear baselines.
3. **Evaluation Metrics:** Evaluate using **Macro F1** (to account for class imbalance) alongside a confusion matrix.
4. **Error Analysis:** Inspect misclassified examples—specifically targeting sarcasm, mixed-sentiment tweets, and tweets referencing multiple airlines simultaneously.

---

## Project Idea 2: Identifying Dangerous Attacking Sequences in Football Event Data

### Core Idea
Each football match can be represented as a sequential stream of discrete events (passes, carries, pressures, dribbles, shots, etc.). This project investigates whether short event sequences preceding a shot exhibit predictable patterns and whether a sequence model can flag dangerous attacking sequences in real time before a shot occurs. This is a **Nail-type** project driven by a concrete predictive question, fitting a **Basic-to-Medium track** since the raw data is publicly available while sequence labeling and modeling require careful design.

### Dataset
* **Source:** [StatsBomb Open Data](https://github.com/statsbomb/open-data) (event-level JSON match files in `data/events/`)
* **Structure & Scope:** Each event entry contains event type, team, player, pitch location, timestamp, and possession metadata (one sample match contains ~3,760 events across 28 players and ~24 event types; 360 tracking data is excluded).
* **Sampling Plan:** Aggregate 10–20 matches from the same competition to provide sufficient sequence volume for model training.

### Preprocessing & Labeling
* **Tokenization:** Map each event to a discrete token based on its event type (e.g., `Pass`, `Carry`, `Pressure`, `Shot`), optionally augmented with pitch zone discretization.
* **Noise Filtering:** Run ablation experiments comparing model performance with and without high-frequency, low-signal events (such as `Ball Receipt*` and `Carry`).
* **Data Splitting:** Split train and test sets strictly by **match** rather than by individual event to prevent data leakage and evaluate generalization to unseen games.
* **Labeling Strategy:** Label a possession sequence as *dangerous* if a shot occurs within the next $N$ events (since shots are rare, a lookahead window provides denser positive supervision than next-event shot prediction). We will evaluate sensitivity across multiple values of $N$.

---

## Project Idea 3: How Review Length Affects Sentiment Classification Models (Initial Draft)

### Overview
Investigate how movie review length influences the classification performance of traditional linear models versus recurrent neural networks on binary sentiment classification, following the **Basic track**.

### Dataset
* **Source:** [IMDb Large Movie Review Dataset](https://huggingface.co/datasets/stanfordnlp/imdb) (50,000 labeled reviews: 25,000 train / 25,000 test)
* **Key Features:** `text`, `label` (positive/negative), and derived `review_length` (word count used to segment reviews into short, medium, and long groups).

### Proposed Methods
1. **Baseline:** TF-IDF features + Logistic Regression.
2. **LSTM:** Word embeddings + LSTM to capture sequential word order and long-term dependencies.
3. **GRU:** Word embeddings + GRU to compare a simpler gated recurrent architecture against LSTM.
4. **Length & Truncation Analysis:** Compare performance across short, medium, and long review buckets, and test maximum input sequence thresholds (128, 256, and 512 tokens) to measure information loss from truncation.
5. **Evaluation:** Compare accuracy, F1-score, confusion matrices, and qualitative error patterns across architectures.