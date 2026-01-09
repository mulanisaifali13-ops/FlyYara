from src.helper import load_csv_files, text_split, download_hugging_face_embeddings
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Step 1: Load PDF documents
print("Loading PDF files...")
extracted_data = load_csv_files(data="Data/")

# Step 2: Split into text chunks
print("Splitting documents into chunks...")
text_chunks = text_split(extracted_data)

# Step 3: Load Hugging Face Embeddings
print("Downloading embedding model...")
embeddings = download_hugging_face_embeddings()

# Step 4: Initialize ChromaDB Client
print("Connecting to ChromaDB...")
client = chromadb.Client(Settings())
collection = client.get_or_create_collection(name="airport_chatbot_chunks")

# Step 5: Prepare documents and metadata
print("Preparing documents and metadata...")
texts = [chunk.page_content for chunk in text_chunks]
metadatas = [chunk.metadata for chunk in text_chunks]
ids = [f"chunk_{i}" for i in range(len(text_chunks))]

# Step 6: Generate Embeddings
print("Generating embeddings...")
chunk_embeddings = embeddings.embed_documents(texts)

# Step 7: Store in ChromaDB
print("Storing data in ChromaDB...")
# collection.add(
#     embeddings=chunk_embeddings,
#     documents=texts,
#     metadatas=metadatas,
#     ids=ids
#)

# Store in smaller batches (e.g., 500 per batch)
batch_size = 500
for i in range(0, len(texts), batch_size):
    collection.add(
        embeddings=chunk_embeddings[i:i+batch_size],
        documents=texts[i:i+batch_size],
        metadatas=metadatas[i:i+batch_size],
        ids=ids[i:i+batch_size]
    )


print("All data has been embedded and stored successfully in ChromaDB.")
