from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import fitz
import chromadb
from groq import Groq
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

embedder = SentenceTransformer("all-MiniLM-L6-v2")

groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

chroma = chromadb.Client()
collection = chroma.get_or_create_collection("documents")

def chunk_text(text, size=500, overlap=50):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i+size]))
        i += size - overlap
    return chunks

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    if file.filename.endswith(".pdf"):
        doc = fitz.open(stream=content, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
    else:
        text = content.decode("utf-8", errors="ignore")

    chunks = chunk_text(text)
    embeddings = embedder.encode(chunks).tolist()

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        collection.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[f"{file.filename}_{i}"],
            metadatas=[{"source": file.filename}]
        )

    return {"chunks": len(chunks), "filename": file.filename}

class Query(BaseModel):
    question: str

@app.post("/query")
async def query(body: Query):
    q_embedding = embedder.encode([body.question]).tolist()[0]

    results = collection.query(query_embeddings=[q_embedding], n_results=4)
    context = "\n\n".join(results["documents"][0])
    sources = list(set(m["source"] for m in results["metadatas"][0]))

    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "Answer questions using only the provided context. Be concise and accurate. If the answer isn't in the context, say so."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {body.question}"}
        ]
    )

    return {"answer": response.choices[0].message.content, "sources": sources}