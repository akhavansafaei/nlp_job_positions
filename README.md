# NLP Job Position Classification

A Natural Language Processing project for automated job advertisement classification using machine learning models and various text representation techniques.

## Project Overview

This project implements an automated job advertisement classification system that can predict the category of job postings. The system uses NLP techniques to preprocess text data and machine learning models to classify job advertisements into four categories:

- **Accounting & Finance**
- **Engineering**
- **Healthcare & Nursing**
- **Sales**

## Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Data](#data)
- [Installation](#installation)
- [Usage](#usage)
- [Methodology](#methodology)
- [Results](#results)
- [Requirements](#requirements)

## Features

- Text preprocessing pipeline (tokenization, stopword removal, frequency filtering)
- Multiple feature representation methods:
  - Bag-of-words count vectors
  - Word2Vec unweighted embeddings
  - TF-IDF weighted embeddings
- Job classification using Logistic Regression
- Performance comparison of different feature representations
- Analysis of using job titles vs descriptions vs combined features

## Project Structure

```
nlp_job_positions/
├── data.zip                    # Job advertisement dataset (4 categories)
├── task1.ipynb                 # Text preprocessing notebook
├── task2_3.ipynb              # Feature generation & classification notebook
├── stopwords_en.txt           # English stopwords list
├── vocab.txt                  # Vocabulary (word:index format)
├── count_vectors.txt          # Count vector representations
└── README.md                  # Project documentation
```

## Data

### Dataset Structure

The dataset (`data.zip`) contains job advertisements organized into 4 categories:

- **Healthcare_Nursing**: 198 job postings
- **Accounting_Finance**: 191 job postings
- **Sales**: 156 job postings
- **Engineering**: 231 job postings

**Total**: 776 job advertisements

### Job Advertisement Format

Each job posting is stored as a `.txt` file with the following structure:

```
Title: [Job Title]
Webindex: [Unique ID]
Company: [Company Name]
Description: [Job Description Text]
```

## Installation

### Prerequisites

- Python 3.x
- Jupyter Notebook

### Required Libraries

```bash
pip install pandas numpy scikit-learn gensim scipy
```

### Setup

1. Clone the repository
2. Extract `data.zip` to create the `data/` directory
3. Install required dependencies
4. Open Jupyter notebooks to run the analysis

## Usage

### Task 1: Text Preprocessing

Run `task1.ipynb` to perform basic text preprocessing:

```python
# The notebook performs:
# 1. Data loading and examination
# 2. Tokenization using regex pattern: r"[a-zA-Z]+(?:[-'][a-zA-Z]+)?"
# 3. Lowercase conversion
# 4. Removal of words with length < 2
# 5. Stopword removal
# 6. Removal of single-occurrence words
# 7. Removal of top 50 most frequent words
# 8. Vocabulary building
```

**Outputs:**
- `vocab.txt`: Vocabulary file (word:index format)
- `df.csv`: Preprocessed data as DataFrame
- `preprocessed_job_ads.zip`: Preprocessed text files

### Task 2 & 3: Feature Generation & Classification

Run `task2_3.ipynb` to generate features and train models:

```python
# The notebook performs:
# 1. Count vector generation
# 2. Unweighted word embeddings (Word2Vec)
# 3. TF-IDF weighted word embeddings
# 4. Model training and evaluation
# 5. Performance comparison
```

**Outputs:**
- `count_vectors.txt`: Count vector representations
- `unweighted_embeddings.txt`: Unweighted embeddings
- `tfidf_weighted_embeddings.txt`: TF-IDF weighted embeddings

## Methodology

### 1. Text Preprocessing

- **Tokenization**: Uses regex pattern for word extraction
- **Normalization**: Converts all text to lowercase
- **Filtering**: Removes short words, stopwords, rare words, and very frequent words
- **Vocabulary**: Builds a cleaned vocabulary for feature extraction

### 2. Feature Representation

Three approaches for converting text to numerical features:

#### a) Count Vectors (Bag-of-Words)
Represents each document as a sparse vector of word counts based on the vocabulary.

#### b) Unweighted Word Embeddings
Uses pre-trained Google News Word2Vec (300 dimensions) to generate dense vector representations by averaging word vectors.

#### c) TF-IDF Weighted Embeddings
Combines TF-IDF weights with Word2Vec embeddings to create weighted document representations.

### 3. Classification

- **Model**: Logistic Regression
- **Split**: 70% training, 30% testing
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score

## Results

### Best Model Performance

| Feature Representation | Accuracy | Precision | Recall | F1-Score |
|------------------------|----------|-----------|--------|----------|
| **Unweighted Embeddings (Title + Description)** | **88.4%** | **88%** | **88%** | **88%** |
| TF-IDF Weighted Embeddings (Title + Description) | 86.3% | 85% | 85% | 85% |
| Unweighted Embeddings (Title Only) | 88.0% | 88% | 88% | 87% |
| TF-IDF Weighted Embeddings (Description Only) | 83.7% | 83% | 82% | 82% |

### Key Findings

1. **Best Language Model**: Unweighted Word2Vec embeddings performed best when combining title and description information.

2. **Impact of Additional Information**:
   - Using both job title AND description significantly improves classification accuracy
   - Title-only models performed surprisingly well (88.0% accuracy)
   - Description-only models achieved 83.7% accuracy (TF-IDF weighted)

3. **Category-Specific Performance** (Best Model):
   - Accounting & Finance: 94% precision
   - Engineering: 88% precision, 97% recall
   - Healthcare & Nursing: 89% precision, 92% recall
   - Sales: 82% precision, 84% recall

### Performance Comparison

**Using Description Only:**
- Count Vectors: 78.5% accuracy
- Unweighted Embeddings: 82.4% accuracy
- TF-IDF Weighted Embeddings: 83.7% accuracy

**Using Title Only:**
- Count Vectors: 77.3% accuracy
- Unweighted Embeddings: 88.0% accuracy
- TF-IDF Weighted Embeddings: 78.1% accuracy

**Using Title + Description:**
- Count Vectors: 82.4% accuracy
- Unweighted Embeddings: 88.4% accuracy
- TF-IDF Weighted Embeddings: 86.3% accuracy

## Requirements

```
pandas
numpy
scikit-learn
gensim
scipy
re
collections
zipfile
os
```

## Technical Details

### Text Preprocessing Pipeline

1. Extract job information from text files
2. Tokenize using pattern: `r"[a-zA-Z]+(?:[-'][a-zA-Z]+)?"`
3. Convert to lowercase
4. Remove words with length < 2 characters
5. Remove stopwords from `stopwords_en.txt`
6. Filter words appearing only once (term frequency)
7. Remove top 50 most frequent words (document frequency)
8. Build and save vocabulary

### Feature Extraction

**Count Vectors:**
```python
CountVectorizer(vocabulary=vocab)
```

**Word2Vec Embeddings:**
- Model: `word2vec-google-news-300`
- Dimension: 300
- Aggregation: Mean of word vectors

**TF-IDF Weighting:**
```python
TfidfVectorizer(vocabulary=vocab)
# Apply weights to word embeddings
```

### Classification Model

```python
LogisticRegression(max_iter=1000)
train_test_split(test_size=0.3, random_state=42)
```

## Future Improvements

- Experiment with deep learning models (LSTM, BERT)
- Implement cross-validation for more robust evaluation
- Add support for multi-label classification
- Explore other pre-trained embeddings (GloVe, FastText)
- Implement feature selection techniques
- Add data augmentation methods

## Student Information

- **Assignment**: Milestone I Natural Language Processing
- **Course**: COSC2820 Advanced Programming for Data Science
- **Student Name**: Golnaz Akbari
- **Student ID**: 3852157
- **Date**: May 8, 2024

## License

This project is part of an academic assignment.

## Acknowledgments

- Pre-trained Word2Vec model from Google News
- Scikit-learn for machine learning tools
- Gensim for word embedding utilities
