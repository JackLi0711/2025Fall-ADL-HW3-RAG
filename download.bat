@echo off

REM Download the fine-tuned model checkpoints from Google Drive
gdown --folder 1LTjFV5DZbV7GCmG6qKzOurmqd4GUm_h2 -O models/retriever --remaining-ok --no-check-certificate
gdown --folder 1OO--5ovhjjDiiyIIjSPItDV5ZW76vSCM -O models/reranker --remaining-ok --no-check-certificate
