# Fake News Detection Using BERT

## Overview

Fake news and misinformation have become significant challenges in the digital era. Social media platforms and online news portals allow information to spread rapidly, making it difficult to verify the authenticity of content.

This project presents an AI-powered Fake News Detection System built using BERT (Bidirectional Encoder Representations from Transformers). The model is fine-tuned on a labeled news dataset and can classify a news article as either REAL or FAKE.

The application provides a simple web interface where users can enter a news article and receive an instant prediction along with confidence scores.

---

## Features

- Real-time fake news detection
- Fine-tuned BERT transformer model
- Confidence score generation
- Interactive Streamlit web interface
- Cloud deployment using Hugging Face Spaces
- Fast and user-friendly prediction system

---

## Technology Stack

### Frontend

- Streamlit

### Backend

- Python

### Deep Learning

- PyTorch
- Hugging Face Transformers
- BERT Base Uncased

### Data Processing

- Pandas
- NumPy
- Scikit-Learn

### Deployment

- Hugging Face Spaces
- Docker

---

## Dataset

The model was trained using two datasets:

### Fake News Dataset

- Fake.csv

### Real News Dataset

- True.csv

Dataset preprocessing included:

- Data cleaning
- Missing value removal
- Label encoding
- Train-validation split

---

## Model Architecture

The project uses:

BERT Base Uncased

Configuration:

- 12 Transformer Layers
- 12 Attention Heads
- Hidden Size: 768
- Approximately 110 Million Parameters

The model is fine-tuned for binary classification:

Class 0 → REAL

Class 1 → FAKE

---

## Training Process

### Data Preparation

- Load datasets
- Merge real and fake news
- Assign labels
- Split dataset into training and validation sets

### Tokenization

News articles are tokenized using the BERT tokenizer.

### Fine-Tuning

The pre-trained BERT model is fine-tuned on the fake news dataset using:

- AdamW Optimizer
- Cross Entropy Loss
- Hugging Face Trainer API

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score

---

## System Workflow

User Input
↓
BERT Tokenizer
↓
Token IDs
↓
BERT Transformer Layers
↓
Classification Head
↓
REAL / FAKE Prediction
↓
Confidence Score

---

## Deployment

The application is deployed using:

- Hugging Face Spaces
- Streamlit
- Docker

Users can access the application through a public web link without installing any software.

---

---

## Future Enhancements

- Multi-language support
- Explainable AI predictions
- Fact-checking integration
- RAG-based verification
- Real-time news verification APIs

---

## Authors

Vikas Kushwaha CSE' 2027 NIT Jalandhar

Sai Kiran Reddy CSE' 2027 NIT Jalandhar

Mehul CSE' 2027 NIT Jalandhar

---

## Supervisor

Dr. Swarnima Singh Gautam
Assistant Professor

Department of Computer Science and Engineering

Dr. B. R. Ambedkar National Institute of Technology Jalandhar

---

## Acknowledgements

Special thanks to:

Dr. Swarnima Singh Gautam

Dr. Gopendra

for their guidance and support throughout the project development.
