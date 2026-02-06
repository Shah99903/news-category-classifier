import json
import torch
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from datasets import Dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Loading dataset (same as training)

DATA_PATH = "data/News_Category_Dataset_v3.json"

with open(DATA_PATH, "r") as f:
    data = [json.loads(line) for line in f]

df = pd.DataFrame(data)

# Combine headline + short_description
df["text"] = df["headline"] + " " + df["short_description"]

# Load label encoder
with open("model/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

df["label"] = label_encoder.transform(df["category"])

# Train/validation split (same random state as training)
_, val_df = train_test_split(
    df[["text", "label"]],
    test_size=0.2,
    random_state=42
)

# Loading tokenizer and model

tokenizer = DistilBertTokenizerFast.from_pretrained("model/tokenizer")
model = DistilBertForSequenceClassification.from_pretrained("model/classifier")
model.to(device)
model.eval()

#  Tokenizing validation set

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding=True,
        truncation=True,
        max_length=128
    )

val_dataset = Dataset.from_pandas(val_df)
val_dataset = val_dataset.map(tokenize, batched=True, remove_columns=["text"])
val_dataset.set_format("torch")

#  Running inference
all_preds = []
all_labels = []

with torch.no_grad():
    for i, item in enumerate(val_dataset):
        if i % 5000 == 0 and i > 0:
            print(f"Processed {i} samples...")

        inputs = {
            "input_ids": item["input_ids"].unsqueeze(0).to(device),
            "attention_mask": item["attention_mask"].unsqueeze(0).to(device),
        }


        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()

        all_preds.append(pred)
        all_labels.append(item["label"].item())

#  Metrics
accuracy = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, average="weighted")

print("\n📊 Evaluation Results")
print("----------------------")
print(f"Accuracy        : {accuracy:.4f}")
print(f"F1-score (wt)   : {f1:.4f}")


# Confusion Matrix

cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix shape:", cm.shape)
