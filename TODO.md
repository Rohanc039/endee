# TODO List for RAG-based AI Chatbot using Docker and Endee

- [x] Create chatbot/ directory structure
- [x] Create chatbot/requirements.txt with necessary Python dependencies (streamlit, sentence-transformers, requests, ollama)
- [x] Create chatbot/ingest.py script for document ingestion (embed documents and store in Endee)
- [x] Create chatbot/app.py for the Streamlit chatbot interface (handle chat, retrieval, generation)
- [x] Update endee/docker-compose.yml to add ollama, embedding (if needed), and chatbot services
- [x] Test the Docker Compose setup by building and running
- [ ] Pull Llama 3 model in Ollama: docker exec -it ollama ollama pull llama3
- [ ] Run document ingestion: docker compose --profile ingest up ingester
- [ ] Access chatbot at http://localhost:8501 and test with queries
