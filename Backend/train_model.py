import pandas as pd
import torch
from transformers import XLNetTokenizer, XLNetForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset
import os
import re

# Set the environment variable to disable WandB for cleaner logs
os.environ["WANDB_DISABLED"] = "true"

def preprocess_text(text):
    text = str(text) if not isinstance(text, str) else text
    text = re.sub(r'\W', ' ', text)  # Remove all non-word characters
    text = re.sub(r'\s+', ' ', text)  # Replace multiple spaces with a single space
    text = text.lower()  # Convert to lowercase
    return text

def train_model(fake_csv_path, true_csv_path, model_path='../FrontEnd/saved_model', output_path='../FrontEnd/saved_model'):
    print(f"Loading datasets from {fake_csv_path} and {true_csv_path}...")
    
    # Load the datasets
    fake_df = pd.read_csv(fake_csv_path)
    true_df = pd.read_csv(true_csv_path)
    
    fake_df['label'] = 0
    true_df['label'] = 1
    
    # Combine the datasets
    df = pd.concat([fake_df, true_df]).reset_index(drop=True)
    
    # Sample for quick demonstration (as per user request context)
    df = df.sample(n=min(50, len(df)), random_state=42)
    
    # Preprocess the text column
    print("Preprocessing text data...")
    df['text'] = df['text'].apply(preprocess_text)
    
    # Initialize the tokenizer
    print("Loading tokenizer...")
    tokenizer = XLNetTokenizer.from_pretrained('xlnet-base-cased')
    
    # Convert to Hugging Face Dataset format
    print("Converting to Dataset format...")
    dataset = Dataset.from_pandas(df[['text', 'label']])
    
    # Tokenization function
    def tokenize_function(examples):
        return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=512)
    
    tokenized_datasets = dataset.map(tokenize_function, batched=True)
    
    # Load the base model or the current saved model
    print(f"Loading model from {model_path}...")
    try:
        model = XLNetForSequenceClassification.from_pretrained(model_path, num_labels=2)
    except Exception as e:
        print(f"Failed to load existing model ({e}). Starting with 'xlnet-base-cased' instead.")
        model = XLNetForSequenceClassification.from_pretrained('xlnet-base-cased', num_labels=2)
    
    # Define training arguments
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=1,  # 1 epoch for quick demonstration/update
        per_device_train_batch_size=8,
        save_strategy="epoch",
        logging_dir='./logs',
        logging_steps=100,
        report_to="none"
    )
    
    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets,
        tokenizer=tokenizer
    )
    
    # Train the model
    print("Starting fine-tuning...")
    trainer.train()
    
    # Save the model and tokenizer
    print(f"Saving updated model to {output_path}...")
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    print("Training complete!")

if __name__ == "__main__":
    # Check if files exist before running
    fake_csv = 'Fake.csv'
    true_csv = 'True.csv'
    
    if os.path.exists(fake_csv) and os.path.exists(true_csv):
        train_model(fake_csv, true_csv)
    else:
        print("Dataset files not found. Please check paths.")
