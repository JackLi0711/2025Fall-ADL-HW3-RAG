# Retrieval and Reranking Fine-Tuning + Batch Inference

This repository provides scripts to:
- Fine-tune a dense retriever and a cross-encoder reranker.
- Run batch inference with retrieval, reranking, and generation.

## Prerequisites (environment setup)
- Python 3.12
- GPU with CUDA (recommended). CPU is supported but slower.
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```
- Data layout (expected by scripts under ./data):
  - `train.txt`: line-delimited JSON for training.
  - `test_open.txt`: line-delimited JSON for validation/inference.
  - `corpus.txt`: line-delimited JSON with fields `{"id": ..., "text": ...}`.
  - `qrels.txt`: JSON mapping qid → {pid → relevance label}.
- Retrieval artifacts (for inference):
  - FAISS index and SQLite store under an index folder (defaults inside inference script):
    - `passage_index.faiss`
    - `passage_store.db`

## Fine-tuning

### retriever: fit_retriever.py
- Description: Fine-tunes a bi-encoder (`SentenceTransformer`) with `MultipleNegativesRankingLoss`.
- Example:
  ```bash
  python fit_retriever.py \
    --data_dir ./data \
    --retriever_model_path intfloat/multilingual-e5-small \
    --batch_size 4 \
    --learning_rate 2e-5 \
    --warmup_steps 100 \
    --num_epochs 1 \
    --perform_validation
  ```
- Output:
  - Saved to `models/retriever/{timestamp}__{args.ckpt_dir}`
  - `training_args.json` is saved alongside the checkpoint.

### reranker: fit_reranker.py
- Description: Fine-tunes a cross-encoder with `BCEWithLogitsLoss`; optional validation via `CrossEncoderClassificationEvaluator`.
- Example:
  ```bash
  python fit_reranker.py \
    --data_dir ./data \
    --reranker_model_path cross-encoder/ms-marco-MiniLM-L12-v2 \
    --batch_size 4 \
    --learning_rate 2e-5 \
    --warmup_steps 100 \
    --num_epochs 1 \
    --perform_validation
  ```
- Output:
  - Saved to `models/reranker/{timestamp}__{args.ckpt_dir}`
  - `training_args.json` is saved alongside the checkpoint.

## Inference

### 1) download the fine-tuned models (download.sh)
- Download pre-fine-tuned retriever and reranker checkpoints:
  ```bash
  bash download.sh
  ```

### 2) build the database to store passages and embeddings
- Building sqlite database to store passages, Faiss vector database to store embeddings
  ```bash
  python save_embeddings.py \
    --retriever_model_path [path/to/retriever] \
    --build_db
  ```
- Create `./.env` and place your own [hf_token](https://huggingface.co/docs/hub/security-tokens) into `hf_token="....."`

### 3) run inference: inference_batch.py
- Description:
  - Encodes queries, retrieves TOP_K passages via FAISS, reranks with the cross-encoder, and generates answers with a causal LLM.
  - Prints Recall@K, MRR@K, and Bi-Encoder cosine similarity. Saves records and summary.
  ```bash
  python inference_batch.py \
    --retriever_model_path [path/to/retriever] \
    --reranker_model_path [path/to/reranker] \
    --test_data_path [path/to/test_data]
  ```
- Notes:
  - Adjust batch sizes inside `inference_batch.py` if needed (`BATCH_Q` for retrieval, `BATCH_GEN` for generation).
  - Ensure the FAISS index/SQLite files exist within `--index_folder`.
