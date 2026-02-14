from transformers import AutoModelForSequenceClassification, AutoTokenizer
from peft import PeftModel

# Load the base model first
model = AutoModelForSequenceClassification.from_pretrained("toxic_lora_model_merged")

# Load LoRA adapters
model = PeftModel.from_pretrained(base_model, "toxic_lora_model")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
