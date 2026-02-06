from fastapi import FastAPI
import torch
import pickle
import webbrowser
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from backend.database import conn, cursor
from backend.schema import PredictRequest, PredictResponse

app = FastAPI(
    title="News Category Classification API",
    description="Predicts news category using a fine-tuned DistilBERT model",
    version="1.0"
)

# --------- LOADING MODEL ON STARTUP ---------
tokenizer = None
model = None
label_encoder = None

@app.on_event("startup")
def startup_event():
    global tokenizer, model, label_encoder

    tokenizer = DistilBertTokenizerFast.from_pretrained("model/tokenizer")
    model = DistilBertForSequenceClassification.from_pretrained("model/classifier")
    model.eval()

    with open("model/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    # Automatic-open Swagger UI
    webbrowser.open("http://127.0.0.1:8000/docs")


# --------- ROOT ENDPOINT ---------
@app.get("/")
def read_root():
    return {
        "message": "News Category Classification API is running",
        "docs": "http://127.0.0.1:8000/docs"
    }


# --------- PREDICTION ENDPOINT ---------
@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)

    confidence, predicted_class = torch.max(probs, dim=1)
    category = label_encoder.inverse_transform([predicted_class.item()])[0]

    cursor.execute(
        "INSERT INTO predictions (input_text, predicted_category, confidence) VALUES (?, ?, ?)",
        (request.text, category, confidence.item())
    )
    conn.commit()

    return {
        "predicted_category": category,
        "confidence": round(confidence.item(), 2)
    }
