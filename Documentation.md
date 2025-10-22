# ML Challenge 2025: Smart Product Pricing Solution 

**Team Name:** Kernel Crusaders

**Team Members:**
- Shulin Agarwal
- Sahil Raghuvansh
- Shyamsundar Paramsivam  

**Submission Date:** 12 October 2025

---

## 1. Executive Summary
This project leverages a **multimodal deep learning architecture** to predict product prices by integrating textual descriptions, product images, and structured numerical features. Textual data is processed using a **fine-tuned DistilBERT**, while images are encoded with a **frozen Vision Transformer (ViT)** backbone, and additional handcrafted features like “items per quantity” are extracted through regex-based parsing. These modalities are fused into a unified neural network, enabling the model to capture semantic, visual, and quantitative cues simultaneously—resulting in a more robust and context-aware price prediction system.

---

## 2. Methodology Overview

### 2.1 Problem Analysis
The pricing challenge was approached as a regression problem, where the goal is to predict the price of a product based on its catalog description and corresponding image. During exploratory data analysis (EDA), it became evident that key pricing determinants are often embedded in textual cues—such as brand names, product specifications, and quantity indicators (e.g., “Pack of 3”). Additionally, product images provide valuable contextual information (e.g., packaging type, size, or visual branding) that may not be explicitly stated in text. A notable insight was that price distribution is highly skewed, which led to the decision to apply a logarithmic transformation on prices to stabilize variance and make the regression more stable. Furthermore, textual patterns like “x2”, “count 5”, and “pack of 6” were identified as strong signals for quantity-based pricing, motivating the regex-based `extract_ipq` feature engineering.

**Key Observations:**
- Text fields contained rich, structured signals embedded in natural language.
- Image data complemented textual information, capturing visual attributes affecting price.
- Price values exhibited heavy right skewness, warranting log transformation for better model performance.
- Quantitative patterns like “pack of N” were frequent and correlated with pricing, motivating their explicit extraction.

### 2.2 Solution Strategy
**Approach Type:** Single Model (Multimodal Deep Learning) 

**Core Innovation:** The solution combines **three distinct modalities—text, image, and numeric features—into a single end-to-end trainable model**. Text is encoded using **fine-tuned DistilBERT**, images through a **frozen Vision Transformer (ViT)** backbone, and numeric features are extracted from text using a lightweight regex-based parser. These representations are concatenated and passed through a fully connected prediction head, enabling the model to jointly learn semantic, visual, and structured patterns that influence product pricing. Additionally, learning rate scheduling, regularization through weight decay, and selective fine-tuning strategies were employed to optimize training stability and performance.

---

## 3. Model Architecture

### 3.1 Architecture Overview
The model follows a **multimodal fusion architecture** that processes three types of inputs — **text**, **images**, and **numeric features** — through separate pipelines and then concatenates their representations into a shared fully connected prediction head.

```mathematica
           ┌────────────────────┐
           │   Catalog Text     │
           └─────────┬──────────┘
                     │  Tokenization (DistilBERT Tokenizer)
                     ▼
            ┌──────────────────────┐
            │   DistilBERT Encoder │
            └─────────┬────────────┘
                      │ CLS token (Text Embedding)
                      ▼
   ┌─────────────────────────────────────┐
   │ Concatenation Layer                 |
   |                (Text + Image + IPQ) │
   └─────────────────┬───────────────────┘
                     │
                     ▼
        ┌────────────────────────────┐
        │  Fully Connected Head      │
        │  (LayerNorm → Linear →     │
        │   GELU → Dropout → Linear) │
        └────────────┬───────────────┘
                     │
                     ▼
              Predicted Log Price

```

### 3.2 Model Components

**Text Processing Pipeline:**
- Preprocessing steps:
  - Lowercasing and regex-based extraction for “items per quantity” feature.  
  - Tokenization with `AutoTokenizer` using a max sequence length of 128, truncation, and padding.
- Model type:
  - `DistilBERT` (`distilbert-base-uncased`) from HuggingFace Transformers.
  - Fine-tuning enabled (all layers trainable).
- Key parameters:
  - Max sequence length = 128
  - Hidden size = 768 (DistilBERT CLS token)
  - Attention mask used for padded tokens
  - Outputs CLS token embedding as text representation

**Image Processing Pipeline:**
- Preprocessing steps:
  - Resize to 224×224 pixels 
  - Random horizontal flip, color jitter, and random rotation (train only)
  - Normalization with ImageNet mean/std
  - Validation uses only resize + normalization (no augmentation)
- Model type:
  - Vision Transformer (`vit_base_patch16_224`) from the timm library.
  - Pretrained on ImageNet, used as a frozen feature extractor (no fine-tuning by default).
- Key parameters:
  - Image size = 224×224
  - `num_classes = 0` to use penultimate feature vector
  - `image_model.num_features` determines feature dimensionality (typically 768 or 1024 depending on the ViT variant)
  - Parameters frozen to reduce training cost and stabilize convergence

---

## 4. Model Performance

### 4.1 Validation Results
- **SMAPE Score:** 46.474

---

## 5. Conclusion
This project successfully demonstrates how **multimodal deep learning** can be leveraged to enhance product price prediction by combining textual, visual, and numeric signals within a unified architecture. By fine-tuning DistilBERT for text, using ViT for image features, and engineering quantity-based numerical features, the model effectively captures complementary information that impacts pricing. Key lessons include the importance of **feature fusion**, **log-transformation for skewed targets**, and leveraging **pretrained backbones** to achieve strong performance with limited training epochs.

---

## Appendix

### A. Code artefacts
*Include drive link for your complete code directory*

---