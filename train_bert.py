import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from transformers import Trainer, TrainingArguments
import torch

# Load dataset
data = pd.read_csv("dataset/train.csv")

# OPTIONAL: use smaller sample for faster testing
# remove this line when doing final training
data = data.sample(2000)

# Extract text
texts = data["tweet"].tolist()

# Convert class to binary label
labels = data["class"].apply(lambda x: 0 if x == 2 else 1).tolist()

# Train test split
train_texts, test_texts, train_labels, test_labels = train_test_split(
    texts, labels, test_size=0.2, random_state=42
)

# Load tokenizer
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

# Tokenize text
train_encodings = tokenizer(
    train_texts,
    truncation=True,
    padding=True,
    max_length=128
)

test_encodings = tokenizer(
    test_texts,
    truncation=True,
    padding=True,
    max_length=128
)

# Create Dataset Class
class CyberDataset(torch.utils.data.Dataset):

    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):

        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])

        return item

    def __len__(self):
        return len(self.labels)

train_dataset = CyberDataset(train_encodings, train_labels)
test_dataset = CyberDataset(test_encodings, test_labels)

# Load model
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=2
)

# Training settings (faster)
training_args = TrainingArguments(
    output_dir="models/distilbert_model",
    num_train_epochs=1,
    per_device_train_batch_size=4,
    logging_steps=50
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

# Train model
trainer.train()

# Save model
model.save_pretrained("models/distilbert_model")
tokenizer.save_pretrained("models/distilbert_model")

print("Training completed successfully")