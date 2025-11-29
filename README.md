# CLIP Image-Text Search: Cross-Modal Retrieval with Shared Embeddings

## Abstract

This repository demonstrates cross-modal search using OpenAI's CLIP (Contrastive Language-Image Pre-training) model. By embedding both images and text into a shared 512-dimensional vector space, we enable two powerful capabilities: finding images using natural language queries (text → image) and finding semantically similar images (image → image). This project illustrates the foundational technique behind multimodal LLMs, where vision encoders like CLIP bridge the gap between visual and linguistic understanding.

## 1. Introduction

### 1.1 The Cross-Modal Problem

Traditional search systems operate within a single modality: text search finds text, image search requires an image query. But humans think across modalities—we can describe a picture in words, or visualize a description. Cross-modal retrieval bridges this gap.

### 1.2 CLIP's Innovation

CLIP, developed by OpenAI, learns to embed images and text into a shared vector space by training on 400 million image-text pairs from the internet. The key insight: if an image and its caption should have similar embeddings, then any text semantically related to an image will naturally be close in the embedding space.

### 1.3 Why This Matters

CLIP is the image encoder used in most modern multimodal LLMs:
- **Llama 3.2** — Uses a ViT trained similarly to CLIP
- **LLaVA** — Uses CLIP directly
- **Molmo** — Uses CLIP/OpenCLIP
- **GPT-4V** — Uses a CLIP-style architecture

Understanding CLIP is understanding the vision component of multimodal AI.

## 2. Background

### 2.1 Contrastive Learning

CLIP uses contrastive learning: given a batch of image-text pairs, it learns to maximize similarity between matching pairs while minimizing similarity between non-matching pairs.
```
Training Objective:
- Image of a dog + "a photo of a dog" → HIGH similarity
- Image of a dog + "a photo of a car" → LOW similarity
```

### 2.2 Shared Embedding Space

After training, CLIP produces:
- **Image encoder**: Image → 512-dim vector
- **Text encoder**: Text → 512-dim vector

Both vectors live in the same space, enabling direct comparison via cosine similarity.

### 2.3 Zero-Shot Capability

Because CLIP learned from natural language supervision (not fixed labels), it can recognize concepts it was never explicitly trained to classify. "Vacation destination" finds beach images without ever seeing that phrase during training.

## 3. Architecture

### 3.1 System Overview
```
┌─────────────────────────────────────────────────────────────┐
│                    INDEXING PHASE                           │
├─────────────────────────────────────────────────────────────┤
│  Images ──► CLIP Image Encoder ──► Image Embeddings         │
│                                      (N × 512 matrix)       │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                TEXT → IMAGE SEARCH                          │
├─────────────────────────────────────────────────────────────┤
│  Text Query ──► CLIP Text Encoder ──► Query Embedding       │
│                                         (1 × 512 vector)    │
│                                                             │
│  Query Embedding · Image Embeddings ──► Similarity Scores   │
│                                                             │
│  Sort by Score ──► Top-K Images                             │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                IMAGE → IMAGE SEARCH                         │
├─────────────────────────────────────────────────────────────┤
│  Query Image ──► CLIP Image Encoder ──► Query Embedding     │
│                                          (1 × 512 vector)   │
│                                                             │
│  Query Embedding · Image Embeddings ──► Similarity Scores   │
│                                                             │
│  Sort by Score ──► Top-K Similar Images                     │
└─────────────────────────────────────────────────────────────┘
```

### 3.2 CLIP Model Details

| Component | Specification |
|-----------|---------------|
| Model | `openai/clip-vit-base-patch32` |
| Image Encoder | Vision Transformer (ViT-B/32) |
| Text Encoder | Transformer (63M parameters) |
| Embedding Dimension | 512 |
| Image Input | 224 × 224 pixels |
| Patch Size | 32 × 32 pixels |

### 3.3 The Vision Transformer (ViT)

CLIP's image encoder splits images into patches and processes them like tokens:
```
224×224 image → 49 patches (7×7 grid of 32×32 patches)
                → Linear projection to embeddings
                → Transformer encoder
                → 512-dim output vector
```

This is the same architecture used as the "image encoder" in multimodal LLMs.

## 4. Implementation

### 4.1 Image Corpus

We use 8 diverse images from Unsplash:

| Label | Content |
|-------|---------|
| dog | Golden retriever |
| cat | Orange tabby cat |
| car | Classic muscle car |
| beach | Tropical beach scene |
| mountain | Snow-capped peaks |
| food | Colorful salad bowl |
| city | Urban skyline |
| forest | Dense green forest |

### 4.2 Core Functions
```python
def get_image_embeddings(images):
    """Convert images to normalized 512-dim vectors"""
    inputs = processor(images=images, return_tensors="pt")
    embeddings = model.get_image_features(**inputs)
    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
    return embeddings.numpy()

def get_text_embedding(text):
    """Convert text to normalized 512-dim vector"""
    inputs = processor(text=text, return_tensors="pt")
    embedding = model.get_text_features(**inputs)
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.numpy()

def search_images_by_text(query, top_k=3):
    """Find images most similar to text query"""
    query_embedding = get_text_embedding(query)
    similarities = np.dot(image_embeddings, query_embedding.T).squeeze()
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return [(labels[i], similarities[i]) for i in top_indices]

def search_images_by_image(image_idx, top_k=3):
    """Find images most similar to query image"""
    query_embedding = image_embeddings[image_idx]
    similarities = np.dot(image_embeddings, query_embedding.T).squeeze()
    # Exclude query image itself
    ...
```

### 4.3 Normalization

Embeddings are L2-normalized before comparison:
```python
embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
```

This ensures cosine similarity equals dot product, simplifying computation.

## 5. Results

### 5.1 Text → Image Search

| Query | Top Match | Score | Analysis |
|-------|-----------|-------|----------|
| "a cute pet" | cat | 0.259 | Pets identified without keyword match |
| "vacation destination" | beach | 0.241 | Abstract concept → concrete scene |
| "something to eat" | food | 0.239 | Functional description works |
| "urban skyline" | city | 0.244 | Architectural concept understood |
| "nature and trees" | forest | 0.268 | Natural scene clustering |

### 5.2 Image → Image Search

| Query Image | Most Similar | Score | Interpretation |
|-------------|--------------|-------|----------------|
| dog | cat | 0.797 | Animals cluster together |
| cat | dog | 0.797 | Symmetric similarity |
| beach | forest | 0.764 | Nature scenes cluster |
| mountain | forest | 0.738 | Outdoor landscapes |
| city | beach | 0.703 | Scenic views? |

### 5.3 Discovered Clusters

The embedding space reveals semantic structure:

**Cluster 1: Animals (similarity 0.79)**
```
dog ←→ cat
```

**Cluster 2: Nature Scenes (similarity 0.70-0.76)**
```
beach ←→ forest ←→ mountain
```

**Cluster 3: Urban/Vehicle (similarity ~0.52)**
```
city ←→ car
```

## 6. Discussion

### 6.1 Zero-Shot Understanding

CLIP found relevant images for queries like "vacation destination" and "something to eat" without explicit training on these phrases. This zero-shot capability comes from learning aligned representations across 400M image-text pairs.

### 6.2 Semantic vs. Visual Similarity

Image → Image search reveals both:
- **Visual similarity**: beach and forest share color patterns (blues, greens)
- **Semantic similarity**: dog and cat are visually different but conceptually related

CLIP captures both, weighted toward semantic understanding.

### 6.3 Connection to Multimodal LLMs

In a multimodal LLM like LLaVA or Llama 3.2:
```
Image → CLIP Encoder → Projector → LLM
Text  →                Tokenizer → LLM
```

The CLIP encoder we used here is exactly the "image encoder" component. The projector aligns CLIP's 512-dim space with the LLM's embedding dimension, allowing the language model to "see" images as if they were text tokens.

### 6.4 Limitations

1. **Fixed resolution**: CLIP resizes all images to 224×224, losing detail
2. **Western bias**: Training data skews toward English and Western concepts
3. **Abstract reasoning**: Struggles with counting, spatial relationships, fine-grained text
4. **Similarity scores**: Absolute scores are hard to interpret (0.25 vs 0.79)

## 7. Usage

### Installation
```bash
git clone https://github.com/sgg21004/MultimodalLLMs-Image-Text-Search.git
cd MultimodalLLMs-Image-Text-Search
pip install torch torchvision transformers pillow requests numpy
```

### Run
```bash
python clip_search.py
```

### Expected Output
```
CLIP model loaded!
Loaded 8 images
Embedding images...
Image embeddings shape: (8, 512)

==================================================
TEXT → IMAGE SEARCH
==================================================

Query: 'a cute pet'
  [0.2594] cat
  [0.2428] dog
  [0.1911] car

==================================================
IMAGE → IMAGE SEARCH
==================================================

Query image: 'dog'
  Similar images:
    [0.7968] cat
    [0.6230] beach
    [0.6187] forest
```

## 8. Extensions

### 8.1 Scaling Up

For production use:
- **FAISS**: Efficient similarity search over millions of images
- **Pinecone/Weaviate**: Managed vector databases
- **Batched inference**: Process images in batches for speed

### 8.2 Improved Models

- **CLIP ViT-L/14**: Larger model, better accuracy
- **OpenCLIP**: Open-source CLIP trained on LAION-5B
- **SigLIP**: Google's improved CLIP variant
- **EVA-CLIP**: Enhanced visual representations

### 8.3 Multimodal Applications

This technique powers:
- Google Photos search
- Pinterest visual search
- E-commerce product search
- Content moderation
- Image-based RAG systems

## 9. Conclusion

We implemented cross-modal search using CLIP, demonstrating how images and text can share an embedding space. By encoding both modalities into 512-dimensional vectors, we enabled text-to-image and image-to-image retrieval based purely on semantic similarity. This shared embedding space is the foundation of multimodal AI—the same technique that allows Llama 3.2, GPT-4V, and other multimodal LLMs to understand images alongside text.

## References

1. Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision. *ICML*.

2. Dosovitskiy, A., et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *ICLR*.

3. Schuhmann, C., et al. (2022). LAION-5B: An open large-scale dataset for training next generation image-text models. *NeurIPS*.

4. Raschka, S. (2024). Understanding Multimodal LLMs. *Sebastian Raschka Magazine*.

## License

MIT

---

*Built as part of a systematic study of foundational AI/ML concepts.*