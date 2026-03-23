from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import torch

model = DistilBertForSequenceClassification.from_pretrained("models/distilbert_model")
tokenizer = DistilBertTokenizer.from_pretrained("models/distilbert_model")

text = "You are stupid"

inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)

outputs = model(**inputs)

prediction = torch.argmax(outputs.logits).item()

if prediction == 1:
    print("Cyberbullying detected")
else:
    print("Normal comment")