import json
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import (
    DataCollatorWithPadding,
    DistilBertTokenizerFast,
    DistilBertForSequenceClassification,
    Trainer,
    TrainingArguments
)
from datasets import Dataset

# Loading JSON data
with open("data/News_Category_Dataset_v3.json", "r") as f:
    data = [json.loads(line) for line in f]

df = pd.DataFrame(data)

# Combining headline + description
df["text"] = df["headline"] + " " + df["short_description"]

# Encode labels
label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["category"])

# Train-test split
train_df, val_df = train_test_split(
    df[["text", "label"]],
    test_size=0.2,
    random_state=42
)

# Loading tokenizer
tokenizer = DistilBertTokenizerFast.from_pretrained(
    "distilbert-base-uncased"
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    padding="max_length",
    max_length=128
)


def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding=True,
        truncation=True,
        max_length=128
    )

# Convert to HuggingFace Dataset
train_dataset = Dataset.from_pandas(train_df).map(
    tokenize,
    batched=True,
    remove_columns=["text"]
)

val_dataset = Dataset.from_pandas(val_df).map(
    tokenize,
    batched=True,
    remove_columns=["text"]
)

train_dataset.set_format("torch")
val_dataset.set_format("torch")


# Loading model
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(label_encoder.classes_)
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=2,
    logging_dir="./logs",
    fp16=True
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator
)


# Train
trainer.train()

# Save model & tokenizer
model.save_pretrained("model/classifier")
tokenizer.save_pretrained("model/tokenizer")

# Save label encoder
import pickle
with open("model/label_encoder.pkl", "wb") as f:
    pickle.dump(label_encoder, f)
