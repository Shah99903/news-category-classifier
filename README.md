News Category Classification using Transformers

Assignment Overview

This Assignment implements a machine learning system that predicts the news category for a given news headline or short description.
The system is built using a pretrained Transformer model (DistilBERT), fine-tuned on the HuffPost News Category Dataset and exposed through a FastAPI backend.
All inference requests are persisted using a SQLite database.

This project demonstrates an end-to-end ML pipeline, including data preparation, model training, evaluation, API deployment, and database integration.

Dataset

    Name: News Category Dataset (HuffPost)
    Source: Kaggle
    https://www.kaggle.com/datasets/rmisra/news-category-dataset
    Size: ~210,000 news articles
    Format: JSON
Features:
    🔹headline
    🔹short_description
    🔹category (target label)

Input Text Construction

For each record, the model input is created by combining:

headline + short_description

Model Selection

Model: distilbert-base-uncased

Library: Hugging Face Transformers

Reason for selection:
Pretrained on large English corpora
Faster and lighter than BERT
Well-suited for text classification tasks
The pretrained model is fine-tuned for multi-class news classification.

Tokenization
Tokenizer: DistilBertTokenizerFast
Padding: Enabled
Truncation: Enabled
Maximum sequence length: 128 tokens

Model Training
Framework: PyTorch + Hugging Face Trainer
Task: Multi-class text classification
Epochs: 2
Batch size: 8
Device: GPU (CUDA)
Optimizer: AdamW (default from Trainer)
The model was fine-tuned on the full dataset.
Training converged successfully with decreasing loss.

Evaluation

The model was evaluated on a held-out validation set (20%).

Metrics Reported
Evaluation Results

Accuracy        : 0.7182
F1-score (wt)   : 0.7122
Evaluation was performed using scikit-learn.
Note: Evaluation was accelerated using GPU to efficiently process the validation set.

Backend API

Framework: FastAPI
Purpose: Serve the trained ML model for inference

Endpoint
POST /predict
Request Body

{
  "text": "News headline or short article text"
}


Response Body

{
  "predicted_category": "Business",
  "confidence": 0.87
}

API Features
Accepts raw text input
Runs transformer-based inference
Returns predicted category with confidence
Automatically documented using Swagger UI

Swagger UI:
http://127.0.0.1:8000/docs

Database (SQLite)
Database type: SQLite
Purpose: Persist inference requests
Storage: File-based (predictions.db)

Table Structure
predictions
- id (INTEGER, PRIMARY KEY)
- input_text (TEXT)
- predicted_category (TEXT)
- confidence (REAL)
- created_at (TIMESTAMP)


Only inference data is stored (no training data).

Project Structure
news_category_classifier/
├── data/
│   └── News_Category_Dataset_v3.json
├── model/
│   ├── classifier/
│   ├── tokenizer/
│   └── label_encoder.pkl
├── backend/
│   ├── app.py
│   ├── database.py
│   ├── schema.py
│   └── __init__.py
├── train.py
├── evaluate.py
├── predictions.db
├── requirements.txt
└── README.md

How to Train the Model
python train.py

Training uses a pretrained DistilBERT model and fine-tunes it on the HuffPost dataset.

How to Evaluate the Model
python evaluate.py


This script reports:
Evaluation Results
----------------------
Accuracy        : 0.7182
F1-score (wt)   : 0.7122

How to Run the Backend API
uvicorn backend.app:app --host 127.0.0.1 --port 8000


Open Swagger UI:

http://127.0.0.1:8000/docs

Key Highlights
Uses transfer learning with Transformers
End-to-end ML pipeline (training → evaluation → deployment)
GPU-accelerated training and evaluation
Lightweight SQLite database for persistence
Clean and modular project structure

Notes

SQLite is bundled with Python (sqlite3), no separate installation required.
Startup time includes loading the transformer model into memory.
The project avoids unnecessary complexity and uses only free, reproducible tools.

Conclusion
This project demonstrates practical skills in:
NLP model fine-tuning
Transformer-based text classification
API deployment with FastAPI
Database integration
Real-world ML system design