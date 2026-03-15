# Fake News Detection using DistilBERT

## Problem Statement
Detecting fake news is a critical NLP challenge.
This project fine-tunes a pretrained DistilBERT model
to classify news articles as FAKE or REAL.

## Dataset
- Source: HuggingFace Datasets (GonzaloA/fake_news)
- Labels: 0 = Fake, 1 = Real

## Approach
1. Load and clean dataset
2. Tokenize using DistilBERT tokenizer (max_len=256)
3. Fine-tune DistilBertForSequenceClassification
4. Evaluate with Accuracy, Precision, Recall, F1
5. Error analysis on misclassified samples
6. Improvement: weighted cross-entropy loss for class imbalance

## Model
- Base Model : distilbert-base-uncased
- Framework  : HuggingFace Transformers + PyTorch
- Epochs     : 3
- Batch Size : 16
- LR         : 2e-5

## Metrics (Test Set)
| Metric    | Score  |
|-----------|--------|
| Accuracy  | 98.85% |
| Precision | 98.85% |
| Recall    | 98.85% |
| F1-Score  | 98.85% |

## Improvement Applied
- Weighted CrossEntropyLoss to handle class imbalance

## Key Learnings
- Transformer fine-tuning is powerful even for 2-3 epochs
- Class imbalance significantly affects precision/recall
- DistilBERT is 40% faster than BERT with ~97% of performance
- Error analysis reveals model struggles with satirical content

## How to Run
pip install transformers datasets torch scikit-learn
# Then run all cells in FakeNewsDetection.ipynb
