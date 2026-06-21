# Fake News Detection Using BERT

## Overview

Fake news and misinformation have become major challenges in the digital era. Millions of news articles, social media posts, and online reports are shared daily, making it increasingly difficult to verify the authenticity of information.

This project presents an AI-powered Fake News Detection System built using a fine-tuned BERT (Bidirectional Encoder Representations from Transformers) model. The application analyzes the textual content of a news article and predicts whether it is **REAL** or **FAKE**.

The system leverages the power of transformer-based deep learning models to understand contextual relationships within text and provide accurate classification results in real time.

---

## Live Demo

**Hugging Face Space**

https://huggingface.co/spaces/Vikasgzp/fake-news-detector

---

## Model Repository

The fine-tuned BERT model used in this project is hosted separately on Hugging Face Model Hub.

**Model Link**

https://huggingface.co/spaces/Vikasgzp/fake-news-detector/tree/main/model

---

## Training Repository

The complete model training pipeline, including data preprocessing, tokenization, fine-tuning, and model export, is available in a separate repository.

**Training Repository**

https://github.com/Vikasgzp/fake-news-bert-training

---

## Features

* Real-time fake news classification
* Fine-tuned BERT transformer model
* Confidence score generation
* Interactive Streamlit interface
* Cloud deployment using Hugging Face Spaces
* Dockerized application
* Lightweight deployment architecture
* User-friendly interface

---

## Technology Stack

### Frontend

* Streamlit

### Backend

* Python

### Deep Learning

* PyTorch
* Hugging Face Transformers
* BERT Base Uncased

### Deployment

* Hugging Face Spaces
* Docker

---

## Model Architecture

The application uses a fine-tuned version of:

**BERT Base Uncased**

Model Specifications:

* 12 Transformer Encoder Layers
* 12 Self-Attention Heads
* Hidden Size: 768
* Maximum Sequence Length: 512 Tokens
* Approximately 110 Million Parameters

The final classification layer is fine-tuned for binary classification:

| Label | Class |
| ----- | ----- |
| 0     | REAL  |
| 1     | FAKE  |

---

## System Workflow

```text
User Input
     ↓
BERT Tokenizer
     ↓
Token IDs
     ↓
BERT Transformer
     ↓
Classification Layer
     ↓
Prediction
     ↓
REAL / FAKE
```

---

## Repository Structure

```text
fake-news-bert-app/

├── app.py
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Local Setup

### Clone Repository

```bash
git clone https://github.com/Vikasgzp/fake-news-bert-app.git

cd fake-news-bert-app
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
streamlit run app.py
```

---

## Deployment

The application is deployed using:

* Hugging Face Spaces
* Docker Containerization
* Streamlit

The model is loaded directly from Hugging Face Model Hub during application startup.

This approach keeps the repository lightweight while allowing easy model updates and deployment.

---

## Project Highlights

* Transformer-Based Deep Learning
* Fine-Tuned BERT Model
* Natural Language Processing
* Binary Text Classification
* Cloud Deployment
* Dockerized Environment
* Real-Time Prediction System

---

## Future Enhancements

* Multi-language Support
* Explainable AI Predictions
* Fact-Checking Integration
* Retrieval-Augmented Generation (RAG)
* Real-Time News Verification APIs
* Knowledge Base Integration

---

## Authors

**Vikas Kushwaha** (23103163)

**Sai Kiran Reddy** (23103156)

**Mehul** (23103093)

Department of Computer Science and Engineering

Dr. B. R. Ambedkar National Institute of Technology Jalandhar

---

## Supervisor

**Dr. Swarnima Singh Gautam**

Assistant Professor

Department of Computer Science and Engineering

Dr. B. R. Ambedkar National Institute of Technology Jalandhar

---

## Acknowledgement

We sincerely express our gratitude to **Dr. Swarnima Singh Gautam** for her valuable guidance, support, and encouragement throughout the development of this project.

We also acknowledge **Dr. Gopendra** for his indirect guidance and support during the project.

---

## License

This project is intended for educational, academic, and research purposes.
