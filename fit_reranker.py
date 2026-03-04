import os
import json
import torch
import random
import argparse
import numpy as np
import torch.nn as nn

from datetime import datetime
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample

import sentence_transformers.cross_encoder.CrossEncoder as cross_encoder
import sentence_transformers.cross_encoder.losses as cross_encoder_losses
import sentence_transformers.cross_encoder.evaluation as cross_encoder_evaluation
import sentence_transformers.losses as sentence_transformers_losses


argparser = argparse.ArgumentParser()
argparser.add_argument("--data_dir", type=str, default="./data")
argparser.add_argument("--ckpt_dir", type=str, default="DatasetSize1000_LossBCE_EvalCEC_BatchSize4_WarmStep100_LR2e-5_Epoch1")
argparser.add_argument("--reranker_model_path", type=str, default="cross-encoder/ms-marco-MiniLM-L12-v2")
argparser.add_argument("--dataset_size", type=int, default=None)
argparser.add_argument("--batch_size", type=int, default=4)
argparser.add_argument("--warmup_steps", type=int, default=100)
argparser.add_argument("--learning_rate", type=float, default=2e-5)
argparser.add_argument("--num_epochs", type=int, default=1)
argparser.add_argument("--random_seed", type=int, default=0)
argparser.add_argument("--perform_validation", action="store_true")
argparser.add_argument(
    "--comment", type=list[str], 
    default=[
        "validation set - w/ pos: (1 pos + 4 neg), w/o pos: (all pos from corpus + 5 neg)", 
        "loss_fn - sentence_transformers.cross_encoder.losses.BinaryCrossEntropyLoss()",
        "evaluator - sentence_transformers.cross_encoder.evaluation.CrossEncoderClassificationEvaluator()"
    ]
)
args = argparser.parse_args()

current_time = datetime.now().strftime("%Y_%m_%d__%H_%M_%S")
args.ckpt_dir = f"./models/reranker/{current_time}__{args.ckpt_dir}"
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

# Prepare training examples: for each query, create pairs of (query, passage, label) for positive and negative passages
train_data_processed = []
for item in train_data:
    query = item["rewrite"]
    evidences = item["evidences"]
    labels = item["retrieval_labels"]
    # pos_idx = labels.index(1)
    # pos_passage = evidences[pos_idx]
    # neg_passages = [ev for i, ev in enumerate(evidences) if i != pos_idx]
    for passage, label in zip(evidences, labels):
        train_data_processed.append(InputExample(texts=[query, passage], label=int(label)))

dataset_size = len(train_data_processed) if args.dataset_size is None else args.dataset_size
train_dataset = train_data_processed[:dataset_size]
print(f"Training dataset size: {len(train_dataset)}")

# Prepare validation evaluator
corpus = {}
corpus_path = os.path.join(args.data_dir, "corpus.txt")
with open(corpus_path, "r", encoding="utf-8") as f:
    for line in f.readlines():
        corpus_example = json.loads(line)
        corpus[corpus_example["id"]] = corpus_example["text"]

qrels_path = os.path.join(args.data_dir, "qrels.txt")
with open(qrels_path, "r", encoding="utf-8") as f:
    qrels = json.load(f)

valid_data_path = os.path.join(args.data_dir, "test_open.txt")
with open(valid_data_path, "r", encoding="utf-8") as f:
    valid_data = [json.loads(line) for line in f.readlines()]

valid_data_processed = []
for item in valid_data:
    qid = item["qid"]
    query = item["rewrite"]
    evidences = item["evidences"]
    labels = item["retrieval_labels"]
    if 1 in labels:
        pos_idx = labels.index(1)
        pos_passage = evidences[pos_idx]
        neg_passages = [ev for i, ev in enumerate(evidences) if labels[i] == 0]
        # texts = [query, pos_passage] + neg_passages
        # valid_data_processed.append(InputExample(texts=texts))
        valid_data_processed.append({
            "query": query,
            "positive": [pos_passage],
            "negative": neg_passages,
        })
    else:
        # If no positive passage, still add negatives for evaluation
        pos_pids = qrels[qid].keys()
        pos_passages = [corpus[pid] for pid in pos_pids if pid in corpus]
        neg_passages = [ev for i, ev in enumerate(evidences) if labels[i] == 0]
        # texts = [query] + pos_passages + neg_passages
        # valid_data_processed.append(InputExample(texts=texts))
        valid_data_processed.append({
            "query": query,
            "positive": pos_passages,
            "negative": neg_passages,
        })

dataset_size = len(valid_data_processed) # if args.dataset_size is None else min(args.dataset_size, len(valid_data_processed))
valid_dataset = valid_data_processed[:dataset_size]
print(f"Validation dataset size: {len(valid_dataset)}")

evaluator = None
if args.perform_validation:
    # cross_encoder_evaluation.CrossEncoderRerankingEvaluator
    samples = []
    for item in valid_dataset:
        samples.append({
            "query": item["query"],
            "positive": item["positive"],
            "negative": item["negative"],
        })
    # evaluator = cross_encoder_evaluation.CrossEncoderRerankingEvaluator(samples, batch_size=args.batch_size)
    
    # cross_encoder_evaluation.CrossEncoderClassificationEvaluator
    sentence_pairs = []
    labels = []
    for item in valid_dataset:
        query = item["query"]
        for pos_passage in item["positive"]:
            sentence_pairs.append([query, pos_passage])
            labels.append(1)
        for neg_passage in item["negative"]:
            sentence_pairs.append([query, neg_passage])
            labels.append(0)
    evaluator = cross_encoder_evaluation.CrossEncoderClassificationEvaluator(sentence_pairs, labels, batch_size=args.batch_size)

# Define collate function for DataLoader
def collate_fn(batch):
    # batch is list of InputExample
    texts = [ex.texts for ex in batch]
    labels = [ex.label for ex in batch]

    query = [ex.texts[0] for ex in batch]
    response = [ex.texts[1] for ex in batch]
    label = [ex.label for ex in batch]
    return query, response

train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
total_steps = len(train_dataloader) * args.num_epochs
evaluation_steps = total_steps // 10 if args.perform_validation else None
print(f"Total training steps: {total_steps}, Evaluation steps: {evaluation_steps}.")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")
print(f"Device name: {torch.cuda.get_device_name(DEVICE) if torch.cuda.is_available() else 'CPU'}")

reranker = CrossEncoder(args.reranker_model_path, device=DEVICE)
vram_allocated = torch.cuda.memory_stats()["allocated_bytes.all.current"]
print(f"Reranker VRAM: {torch.cuda.memory_stats()['allocated_bytes.all.current']/1e9:.2f} GB")

# nn.MSELoss(), nn.BCEWithLogitsLoss(), cross_encoder_losses.BinaryCrossEntropyLoss()
loss_fn = cross_encoder_losses.BinaryCrossEntropyLoss(reranker)

reranker.fit(
    train_dataloader, 
    evaluator=evaluator,
    epochs=args.num_epochs, 
    loss_fct=loss_fn,
    warmup_steps=args.warmup_steps, 
    optimizer_params={'lr': args.learning_rate},
    evaluation_steps=evaluation_steps,
    output_path=args.ckpt_dir
)
