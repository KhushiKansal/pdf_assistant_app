import streamlit as st
from PyPDF2 import PdfReader
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import pickle
import os

# Initialize SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')  # free, fast

# PDF text extraction
def extract_text(pdf_file):
    reader = PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

# Split text into chunks
def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i:i+chunk_size]))
    return chunks

# Generate embeddings
def get_embedding(text):
    return np.array(model.encode(text))

# Build or load FAISS index
def build_or_load_index(pdf_name, chunks):
    index_file = f"{pdf_name}_faiss.index"
    embeddings_file = f"{pdf_name}_embeddings.pkl"
    
    if os.path.exists(index_file) and os.path.exists(embeddings_file):
        index = faiss.read_index(index_file)
        with open(embeddings_file, "rb") as f:
            embeddings_list = pickle.load(f)
    else:
        embeddings_list = [get_embedding(chunk) for chunk in chunks]
        dimension = embeddings_list[0].shape[0]
        index = faiss.IndexFlatL2(dimension)
        index.add(np.array(embeddings_list))
        faiss.write_index(index, index_file)
        with open(embeddings_file, "wb") as f:
            pickle.dump(embeddings_list, f)
    
    return index, embeddings_list

# Retrieve relevant chunks
def retrieve(query, index, chunks, embeddings_list, k=3):
    q_emb = get_embedding(query)
    D, I = index.search(np.array([q_emb]), k)
    return [chunks[i] for i in I[0]]

# Generate answer using a simple LLM pipeline (Hugging Face)
from transformers import pipeline
generator = pipeline("text-generation", model="google/flan-t5-small")  # free

def answer_query(query, index, chunks, embeddings_list):
    context_chunks = retrieve(query, index, chunks, embeddings_list)
    context_text = " ".join(context_chunks)
    prompt = f"Context: {context_text}\nQuestion: {query}\nAnswer:"
    result = generator(prompt, max_length=200, do_sample=True)
    return result[0]['generated_text']

# Streamlit UI
st.title("PDF RAG Assistant (Free)")
pdf_file = st.file_uploader("Upload PDF", type="pdf")
query = st.text_input("Ask a question:")

if pdf_file:
    st.write("Extracting PDF text...")
    text = extract_text(pdf_file)
    chunks = chunk_text(text)
    pdf_name = pdf_file.name.replace(".pdf", "")
    st.write("Building / Loading FAISS index...")
    index, embeddings_list = build_or_load_index(pdf_name, chunks)
    st.success("PDF processed successfully!")

if query and pdf_file:
    st.write("Generating answer...")
    answer = answer_query(query, index, chunks, embeddings_list)
    st.write(answer)
