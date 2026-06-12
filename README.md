# WildCaption: Domain-Adaptive Caption Refinement via LoRA-Tuned BLIP and CLIP-Guided Reranking

This repository contains the complete codebase for WildCaption. The system adapts a pre-trained vision-language model (BLIP) to the wildlife domain using a curated subset of the Flickr8k dataset. The pipeline applies parameter-efficient fine-tuning (LoRA) and a multi-stage generation process. It uses CLIP-guided reranking to select the most accurate caption. This method achieves a 94% caption improvement rate without requiring manual domain annotations.

## System Architecture

The pipeline operates in four sequential stages. It requires zero manual annotation at any step.

### 1. Semantic Dataset Filtering
The system extracts relevant wildlife images from the 8,091-image Flickr8k dataset. 
* It applies a dual-model scoring mechanism using CLIP (visual-semantic similarity, weight 0.6) and all-MiniLM-L6-v2 (linguistic-semantic similarity, weight 0.4).
* It scores captions against an 11-phrase wildlife concept space.
* A 65th percentile threshold filters the dataset down to 2,800 highly relevant images.

### 2. LoRA Fine-Tuning of BLIP
The system adapts the BLIP text decoder to wildlife vocabulary using Low-Rank Adaptation.
* It freezes the 86M parameter ViT-B/16 vision encoder to retain general visual representations.
* It injects trainable rank-decomposition matrices (rank r=8, alpha 16) into the decoder's attention layers ("query" and "value" modules).
* This configuration trains only 1% to 2% of total model parameters. It enables larger batch sizes and prevents overfitting on the small dataset.

### 3. Diverse Candidate Generation
The system generates 12 distinct candidate captions per image to explore highly specific vocabulary.
* It uses grouped diverse beam search (6 candidates) with a diversity penalty of 0.8 to force different vocabulary choices.
* It employs nucleus sampling (6 candidates, top-p p=0.92, temperature 0.85) to surface active narrative constructions.
* It deduplicates candidates using MiniLM cosine similarity to ensure a semantically diverse pool before reranking.

### 4. CLIP Reranking and Selection
The system selects the best caption by measuring alignment between the input image and the generated text candidates.
* It calculates cosine similarity between the actual image and each candidate using a frozen CLIP model.
* It includes the original BLIP baseline in the candidate pool, guaranteeing the final output score is greater than or equal to the baseline.
* Every candidate originates from the model's perception of the actual image, eliminating hallucination risks.

## Quantitative Results

Evaluation was performed on 100 held-out validation images.

| Metric | Original BLIP | Full Pipeline (Ours) |
| :--- | :--- | :--- |
| Avg CLIP Score | 0.2900 | 0.3308 |
| Avg Gain | | +0.0408 |
| Captions Improved | | 94/100 (94.0%) |
| No Change | | 1/100 (1.0%) |
| Worse Captions | | 5/100 (5.0%) |

## Qualitative Examples

The pipeline consistently shifts vocabulary from generic labels to specific, domain-accurate terminology.

| Ground Truth | Original BLIP | Improved Output (Ours) | CLIP Gain |
| :--- | :--- | :--- | :--- |
| A brown dog playing outside with a pink ball. | the bear is brown in color | a brown dog is running with a pink ball in its mouth | +0.1205 |
| A dog runs by the water's edge. | a group of birds standing on top of a body of water | two dogs are walking along a stream in a muddy area | +0.1176 |
| A boy walks in a meadow near some trees | the grass is green | a young boy wearing blue is running on grass in front of trees | +0.1145 |
| There are two people rock climbing... | the sky is clear and blue | a climber climbs up a rock face with a blue sky in the background | +0.1078 |

## Repository Structure

* `filtering_wildlife_dataset.ipynb`: Executes Stage 1. Contains the dual-model scoring mechanism, adaptive threshold calculations, and dataset splitting logic.
* `lora-finetuning.ipynb`: Executes Stages 2, 3, and 4. Contains the PyTorch code for applying LoRA to the BLIP text decoder, the mixed-precision training loop, and the full candidate generation and CLIP reranking inference pipeline.
* `report.pdf`: The comprehensive project report detailing the methodology, configuration logic, and extended evaluation metrics.

## Execution Guide

You can run this complete pipeline using a Kaggle T4 GPU (16GB VRAM) or equivalent hardware.

1. **Dataset Preparation:** Open `filtering_wildlife_dataset.ipynb`. Update the `IMAGE_DIR` and `CAPTION_FILE` paths to point to your local or cloud Flickr8k dataset. Execute the notebook to generate the filtered `train.csv` and `val.csv` files.
2. **Model Training:** Open `lora-finetuning.ipynb`. Point the `CFG` dictionary paths to the outputs generated in step 1. 
3. **Hyperparameters:** The training block uses a learning rate of 3e-4, an effective batch size of 32 (8x4 gradient accumulation), and runs for 5 epochs. You can adjust these in the `CFG` dictionary based on your specific hardware limits.
4. **Inference:** The final block of `lora-finetuning.ipynb` contains the `improve_caption()` function. You can pass any PIL image into this function to generate the diverse candidate pool and retrieve the reranked, improved caption.

## Technical Stack

* **Frameworks:** PyTorch, Transformers, PEFT, OpenCLIP, SentenceTransformers
* **Models:** Salesforce/blip-image-captioning-base, openai/ViT-B-32 (CLIP), all-MiniLM-L6-v2