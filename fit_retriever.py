import os
import json
import torch
import random
import argparse
import numpy as np

from datetime import datetime
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses, evaluation


argparser = argparse.ArgumentParser()
argparser.add_argument("--data_dir", type=str, default="./data")
argparser.add_argument("--ckpt_dir", type=str, default="DatasetSizeAll_BatchSize4_WarmStep100_LR2e-5_Epoch1")
argparser.add_argument("--retriever_model_path", type=str, default="intfloat/multilingual-e5-small")
argparser.add_argument("--dataset_size", type=int, default=None)
argparser.add_argument("--batch_size", type=int, default=4)
argparser.add_argument("--warmup_steps", type=int, default=100)
argparser.add_argument("--learning_rate", type=float, default=2e-5)
argparser.add_argument("--num_epochs", type=int, default=1)
argparser.add_argument("--random_seed", type=int, default=0)
argparser.add_argument("--perform_validation", action="store_true")
args = argparser.parse_args()

current_time = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
args.ckpt_dir = f"./models/retriever/{current_time}__{args.ckpt_dir}"
os.makedirs(args.ckpt_dir, exist_ok=True)

args_dict = vars(args)
with open(os.path.join(args.ckpt_dir, "training_args.json"), "w") as f:
    json.dump(args_dict, f, indent=2)

random.seed(args.random_seed)
np.random.seed(args.random_seed)
torch.manual_seed(args.random_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(args.random_seed)

train_data_path = os.path.join(args.data_dir, "train.txt")
with open(train_data_path, "r", encoding="utf-8") as f:
    train_data = [json.loads(line) for line in f.readlines()]

# Prepare training examples: for each query, use positive passage (label=1) and negative passages (label=0)
train_data_processed = []
for item in train_data:
    query = item["rewrite"]
    evidences = item["evidences"]
    labels = item["retrieval_labels"]
    pos_idx = labels.index(1)
    pos_passage = evidences[pos_idx]
    neg_passages = [ev for i, ev in enumerate(evidences) if i != pos_idx]
    # Create example with query, positive, and negatives for MultipleNegativesRankingLoss
    texts = [query, pos_passage] + neg_passages
    train_data_processed.append(InputExample(texts=texts))

dataset_size = len(train_data_processed) if args.dataset_size is None else args.dataset_size
train_dataset = train_data_processed[:dataset_size]
print(f"Training dataset size: {len(train_dataset)}")

# Prepare validation evaluator
valid_data_path = os.path.join(args.data_dir, "test_open.txt")
with open(valid_data_path, "r", encoding="utf-8") as f:
    valid_data = [json.loads(line) for line in f.readlines()]

valid_data_processed = []
for item in valid_data:
    query = item["rewrite"]
    evidences = item["evidences"]
    labels = item["retrieval_labels"]
    if 1 in labels:
        pos_idx = labels.index(1)
        pos_passage = evidences[pos_idx]
        neg_passages = [ev for i, ev in enumerate(evidences) if i != pos_idx]
        texts = [query, pos_passage] + neg_passages
        valid_data_processed.append(InputExample(texts=texts))

dataset_size = len(valid_data_processed) if args.dataset_size is None else min(args.dataset_size, len(valid_data_processed))
valid_dataset = valid_data_processed[:dataset_size]
print(f"Validation dataset size: {len(valid_dataset)}")

evaluator = None
if args.perform_validation:
    valid_pairs = []
    for item in valid_dataset:
        query = item.texts[0]
        pos_passage = item.texts[1]
        valid_pairs.append((query, pos_passage, 1.0))
        for neg_passage in item.texts[2:]:
            valid_pairs.append((query, neg_passage, 0.0))
    sentences1 = [pair[0] for pair in valid_pairs]
    sentences2 = [pair[1] for pair in valid_pairs]
    scores = [pair[2] for pair in valid_pairs]
    evaluator = evaluation.EmbeddingSimilarityEvaluator(sentences1, sentences2, scores, args.batch_size)

train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
total_steps = len(train_dataloader) * args.num_epochs
evaluation_steps = total_steps // 10 if args.perform_validation else None
print(f"Total training steps: {total_steps}, Evaluation steps: {evaluation_steps}.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
print(f"Device name: {torch.cuda.get_device_name(DEVICE) if torch.cuda.is_available() else 'CPU'}")

retriever = SentenceTransformer(args.retriever_model_path, device=DEVICE)
vram_allocated = torch.cuda.memory_stats()["allocated_bytes.all.current"]
print(f"Retriever VRAM: {vram_allocated/1e9:.2f} GB")

# Loss function using cosine similarity
loss_fn = losses.MultipleNegativesRankingLoss(retriever)

retriever.fit(
    train_objectives=[(train_dataloader, loss_fn)],
    evaluator=evaluator,
    epochs=args.num_epochs,
    warmup_steps=args.warmup_steps,
    optimizer_params={'lr': args.learning_rate},
    evaluation_steps=evaluation_steps,
    output_path=args.ckpt_dir,
)

