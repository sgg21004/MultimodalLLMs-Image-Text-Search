# clip_search.py

from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch
import requests
from io import BytesIO
import numpy as np

# Load CLIP model and processor
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

print("CLIP model loaded!")

# Sample images from the web
image_urls = [
    ("dog", "https://images.unsplash.com/photo-1561037404-61cd46aa615b?w=400"),
    ("cat", "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=400"),
    ("car", "https://images.unsplash.com/photo-1494976388531-d1058494cdd8?w=400"),
    ("beach", "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=400"),
    ("mountain", "https://images.unsplash.com/photo-1464822759023-fed622ff2c3b?w=400"),
    ("food", "https://images.unsplash.com/photo-1546069901-ba9599a7e63c?w=400"),
    ("city", "https://images.unsplash.com/photo-1480714378408-67cf0d13bc1b?w=400"),
    ("forest", "https://images.unsplash.com/photo-1448375240586-882707db888b?w=400"),
]

# Download images
images = []
labels = []

for label, url in image_urls:
    try:
        response = requests.get(url)
        img = Image.open(BytesIO(response.content)).convert("RGB")
        images.append(img)
        labels.append(label)
    except Exception as e:
        print(f"Failed to download {label}: {e}")

print(f"Loaded {len(images)} images")

# Embed all images
def get_image_embeddings(images):
    inputs = processor(images=images, return_tensors="pt", padding=True)
    with torch.no_grad():
        embeddings = model.get_image_features(**inputs)
    embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
    return embeddings.numpy()

# Embed text query
def get_text_embedding(text):
    inputs = processor(text=text, return_tensors="pt", padding=True)
    with torch.no_grad():
        embedding = model.get_text_features(**inputs)
    embedding = embedding / embedding.norm(dim=-1, keepdim=True)
    return embedding.numpy()

# Text to Image search
def search_images_by_text(query, top_k=3):
    query_embedding = get_text_embedding(query)
    similarities = np.dot(image_embeddings, query_embedding.T).squeeze()
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for idx in top_indices:
        results.append((labels[idx], similarities[idx]))
    return results

# Image to Image search
def search_images_by_image(image_idx, top_k=3):
    query_embedding = image_embeddings[image_idx]
    similarities = np.dot(image_embeddings, query_embedding.T).squeeze()
    top_indices = np.argsort(similarities)[::-1][:top_k + 1]  # +1 because it will match itself
    
    results = []
    for idx in top_indices:
        if idx != image_idx:  # Skip the query image itself
            results.append((labels[idx], similarities[idx]))
    return results[:top_k]

# Embed all images
print("Embedding images...")
image_embeddings = get_image_embeddings(images)
print(f"Image embeddings shape: {image_embeddings.shape}\n")

# Text → Image search
test_queries = [
    "a cute pet",
    "vacation destination",
    "something to eat",
    "urban skyline",
    "nature and trees",
]

print("=" * 50)
print("TEXT → IMAGE SEARCH")
print("=" * 50)

for query in test_queries:
    results = search_images_by_text(query)
    print(f"\nQuery: '{query}'")
    for label, score in results:
        print(f"  [{score:.4f}] {label}")

# Image → Image search
print("\n" + "=" * 50)
print("IMAGE → IMAGE SEARCH")
print("=" * 50)

for i, label in enumerate(labels):
    results = search_images_by_image(i)
    print(f"\nQuery image: '{label}'")
    print(f"  Similar images:")
    for sim_label, score in results:
        print(f"    [{score:.4f}] {sim_label}")