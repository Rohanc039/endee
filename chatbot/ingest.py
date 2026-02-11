import os
import requests
import json
from sentence_transformers import SentenceTransformer
import PyPDF2
from docx import Document
import glob

# Configuration
ENDEE_URL = "http://endee-oss:8080/api/v1"  # Service name in docker-compose
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Lightweight embedding model

class DocumentIngester:
    def __init__(self):
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.collection_name = "chatbot_docs"

    def extract_text_from_pdf(self, file_path):
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text

    def extract_text_from_docx(self, file_path):
        doc = Document(file_path)
        text = ""
        for paragraph in doc.paragraphs:
            text += paragraph.text + "\n"
        return text

    def extract_text_from_txt(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()

    def chunk_text(self, text, chunk_size=500, overlap=50):
        words = text.split()
        chunks = []
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            chunks.append(chunk)
        return chunks

    def create_collection(self):
        response = requests.post(f"{ENDEE_URL}/collections", json={
            "name": self.collection_name,
            "dimension": 384,  # Dimension for all-MiniLM-L6-v2
            "metric": "cosine"
        })
        if response.status_code == 201:
            print(f"Collection '{self.collection_name}' created.")
        elif response.status_code == 409:
            print(f"Collection '{self.collection_name}' already exists.")
        else:
            print(f"Error creating collection: {response.text}")

    def ingest_document(self, file_path):
        file_extension = os.path.splitext(file_path)[1].lower()

        if file_extension == '.pdf':
            text = self.extract_text_from_pdf(file_path)
        elif file_extension == '.docx':
            text = self.extract_text_from_docx(file_path)
        elif file_extension == '.txt':
            text = self.extract_text_from_txt(file_path)
        else:
            print(f"Unsupported file type: {file_extension}")
            return

        chunks = self.chunk_text(text)
        embeddings = self.model.encode(chunks)

        vectors = []
        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            vectors.append({
                "id": f"{os.path.basename(file_path)}_{i}",
                "vector": embedding.tolist(),
                "metadata": {
                    "text": chunk,
                    "source": file_path,
                    "chunk_id": i
                }
            })

        # Insert vectors into Endee
        response = requests.post(f"{ENDEE_URL}/collections/{self.collection_name}/vectors", json={
            "vectors": vectors
        })

        if response.status_code == 200:
            print(f"Successfully ingested {len(vectors)} chunks from {file_path}")
        else:
            print(f"Error ingesting document: {response.text}")

    def ingest_directory(self, directory_path):
        self.create_collection()

        for file_path in glob.glob(os.path.join(directory_path, "**/*"), recursive=True):
            if os.path.isfile(file_path) and file_path.lower().endswith(('.pdf', '.docx', '.txt')):
                print(f"Ingesting: {file_path}")
                self.ingest_document(file_path)

if __name__ == "__main__":
    ingester = DocumentIngester()
    # Ingest documents from a directory (you can mount this in Docker)
    ingester.ingest_directory("/app/docs")  # Adjust path as needed
