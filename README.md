# Amazon Reviews Customer Sentiment Analysis

## Project Overview

Customer reviews contain valuable information about customer satisfaction, product issues, recurring complaints, and improvement opportunities.

This project performs an end-to-end analysis of Amazon product reviews using **Python, Pandas, NLP, and Machine Learning**. The project combines exploratory data analysis, text analytics, complaint mining, feature-request discovery, and sentiment classification.

The main objectives are to:

- Measure overall customer sentiment.
- Identify the most common customer complaints.
- Analyze customer satisfaction across available product groups.
- Track sentiment changes over time.
- Compare language used in 1-star and 5-star reviews.
- Discover feature requests hidden in customer feedback.
- Build a machine-learning model to predict sentiment from review text.

---

## Business Problem

Large e-commerce platforms receive thousands of customer reviews. Manually reading every review is difficult and time-consuming.

The business problem addressed in this project is:

> How can customer review data be transformed into actionable insights about customer satisfaction, recurring complaints, product improvement opportunities, and future sentiment prediction?

The project uses descriptive, diagnostic, and predictive analytics to answer this question.

---

## Dataset

The project uses the **Sentiment Analysis of Amazon Product Reviews** dataset from Kaggle.

Dataset source:

Kaggle Dataset: Sentiment Analysis of Amazon Product Reviews

The dataset contains customer review information including:

- Product information
- Star ratings
- Review headlines
- Review text
- Review dates
- Helpful votes
- Verified purchase status
- Sentiment labels

---

## Tools and Technologies

### Programming Language

- Python

### Data Analysis

- Pandas
- NumPy

### Data Visualization

- Matplotlib
- Seaborn
- WordCloud

### Natural Language Processing

- NLTK
- Stopword Removal
- Lemmatization
- N-gram Analysis
- TF-IDF Vectorization

### Machine Learning

- Scikit-learn
- Multinomial Naive Bayes
- Logistic Regression
- Linear SVM

### Model Evaluation

- Accuracy
- Precision
- Recall
- F1-score
- Negative-Class Recall
- Classification Report
- Confusion Matrix
- Error Analysis

---

## Project Workflow

The project follows the workflow below:

1. Business Understanding
2. Data Extraction and Loading
3. Data Understanding
4. Data Quality Audit
5. Data Cleaning
6. Text Preprocessing
7. Exploratory Data Analysis
8. Complaint Analysis
9. Feature Request Mining
10. Machine Learning Problem Definition
11. TF-IDF Feature Engineering
12. Baseline Model Development
13. Machine Learning Model Comparison
14. Model Evaluation
15. Error Analysis
16. Final Model Selection
17. Business Recommendations

---

## Data Cleaning and Preparation

The following preprocessing steps were performed:

- Checked dataset dimensions and column types.
- Identified missing values.
- Checked duplicate rows and duplicate review IDs.
- Removed unusable records with missing review text.
- Handled missing review headlines.
- Converted review dates into datetime format.
- Standardized sentiment labels.
- Created time-based features.
- Created review-length features.
- Combined review headline and review body.
- Preserved raw review text for interpretation.
- Created cleaned review text for NLP analysis.

---

## Text Preprocessing

The review text was prepared using the following NLP pipeline:

Raw Review Text  
→ Lowercase Conversion  
→ URL Removal  
→ HTML Removal  
→ Punctuation Removal  
→ Number Removal  
→ Stopword Treatment  
→ Negation Preservation  
→ Lemmatization  
→ Cleaned Review Text

Important negation words such as `not`, `no`, and `never` were preserved because removing them can change sentiment meaning.

For example:

`not good`

should not become:

`good`

---

# Exploratory Data Analysis

The analysis focuses on six main business questions.

## 1. What Percentage of Reviews Are Positive vs Negative?

The sentiment distribution analysis measures the proportion of positive and negative customer feedback.

### Metrics

- Positive review count
- Negative review count
- Positive review percentage
- Negative review percentage

### Business Value

This provides an overall measure of customer satisfaction and determines whether the sentiment target is imbalanced before machine-learning development.

---

## 2. What Are the Top 10 Most Common Customer Complaints?

Negative customer reviews were analyzed using phrase-level NLP techniques.

The process followed:

Negative Reviews  
→ Text Preprocessing  
→ Bigram and Trigram Extraction  
→ Phrase Frequency Analysis  
→ Original Review Validation  
→ Complaint Theme Interpretation

Phrase extraction was treated as a discovery method rather than automatically assuming that every frequent phrase represented a complaint.

The original reviews were inspected to understand the context behind important phrases.

### Business Value

Complaint analysis helps identify recurring customer pain points that may require product, quality, support, or operational improvements.

---

## 3. Which Categories Have the Highest Satisfaction?

Category-level analysis was first validated by checking whether the dataset contained sufficient category variation.

Where meaningful category comparison was not possible, product-level satisfaction analysis was used as an alternative.

Product satisfaction metrics include:

- Total review count
- Average star rating
- Positive review rate

A minimum review threshold was applied to avoid ranking products based on very small sample sizes.

### Business Value

This analysis helps identify strong-performing products and products requiring further investigation.

---

## 4. How Does Customer Sentiment Change Over Time?

Monthly sentiment trends were analyzed using:

- Monthly review volume
- Positive review rate
- Negative review rate

Sentiment percentages were preferred over raw positive and negative review counts because monthly review volume may change over time.

### Business Value

Trend analysis helps identify:

- Improvements in customer satisfaction
- Declining sentiment
- Periods of unusual dissatisfaction
- Time periods requiring deeper complaint investigation

---

## 5. What Words Are Common in 5-Star vs 1-Star Reviews?

Customer language was compared between highly satisfied and highly dissatisfied customers.

The analysis included:

- Word frequency analysis
- Bigram analysis
- Phrase comparison
- Word clouds

Word clouds were used as supporting exploratory visuals, while business interpretation was based on frequency and phrase-level analysis.

### Business Value

The analysis helps understand the language customers use when describing positive experiences and product problems.

---

## 6. What Feature Requests Are Hidden in Customer Reviews?

Potential product improvement requests were identified using request-oriented language patterns such as:

- `wish`
- `should have`
- `should include`
- `would be better`
- `please add`
- `missing`
- `need more`
- `would like`
- `could have`

The extracted reviews were treated as candidate feature requests and manually validated before interpretation.

### Business Value

Feature request mining helps transform unstructured customer feedback into potential product-development opportunities.

---

# Machine Learning

## Problem Statement

The machine-learning objective is:

> Predict whether a customer review expresses positive or negative sentiment using only the written review text.

This is a **binary text classification problem**.

### Input

Customer review text.

Example:

`The product stopped working after two days.`

### Output

`Negative`

---

## Target Leakage Prevention

The sentiment target has a strong relationship with star rating.

Therefore, star rating is not used as an input feature in the text-classification model.

The model learns sentiment from customer-written text rather than using rating information that may directly reveal the target.

---

## Feature Engineering

Customer review text was converted into numerical features using **TF-IDF Vectorization**.

The TF-IDF configuration includes:

- Unigrams
- Bigrams
- Minimum document-frequency filtering
- Maximum document-frequency filtering
- Sublinear term-frequency scaling

The vectorizer was fitted only on the training dataset to prevent information leakage from the test dataset.

---

## Models Evaluated

The following models were compared:

### 1. Dummy Classifier

Used as a baseline model to establish minimum expected performance.

### 2. Multinomial Naive Bayes

Used as a lightweight probabilistic baseline for text classification.

### 3. Logistic Regression

Used as a strong linear classifier for sparse TF-IDF features.

Class weighting was considered to improve minority-class detection.

### 4. Linear Support Vector Machine

Used because linear SVM models are effective for high-dimensional sparse text features.

---

## Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Negative-class recall
- Classification report
- Confusion matrix

Accuracy was not used as the only model-selection metric because sentiment datasets may contain class imbalance.

Special attention was given to negative-class recall because detecting dissatisfied customers is an important business objective.

<img width="813" height="311" alt="Model Compare" src="https://github.com/user-attachments/assets/130edfe1-3518-461f-914d-0974d615a913" />


---

## Error Analysis

The final model's incorrect predictions were analyzed.

The analysis examined:

- Actual negative reviews predicted as positive
- Actual positive reviews predicted as negative
- Mixed-sentiment reviews
- Very short reviews
- Negation handling
- Indirect criticism
- Product-specific terminology
- Reviews where text sentiment may not clearly align with the assigned label

Error analysis was used to understand model limitations and identify future improvement opportunities.

---
