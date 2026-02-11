import streamlit as st
import requests
import json
from sentence_transformers import SentenceTransformer
import ollama

# Configuration
ENDEE_URL = "http://endee-oss:8080/api/v1"
OLLAMA_URL = "http://ollama:11434"
COLLECTION_NAME = "chatbot_docs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

class RAGChatbot:
    def __init__(self):
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    def retrieve_relevant_docs(self, query, top_k=5):
        # Generate embedding for the query
        query_embedding = self.embedding_model.encode([query])[0].tolist()

        # Search in Endee
        search_payload = {
            "vector": query_embedding,
            "limit": top_k
        }

        response = requests.post(f"{ENDEE_URL}/collections/{COLLECTION_NAME}/search", json=search_payload)

        if response.status_code == 200:
            results = response.json()
            return [hit["metadata"]["text"] for hit in results.get("hits", [])]
        else:
            st.error(f"Error retrieving documents: {response.text}")
            return []

    def generate_response(self, query, context_docs):
        # Prepare context
        context = "\n\n".join(context_docs)
        prompt = f"""You are a helpful AI assistant. Use the following context to answer the user's question. If the context doesn't contain relevant information, say so.

Context:
{context}

Question: {query}

Answer:"""

        # Generate response using Ollama
        try:
            response = ollama.chat(model='llama3', messages=[{'role': 'user', 'content': prompt}])
            return response['message']['content']
        except Exception as e:
            return f"Error generating response: {str(e)}"

def main():
    st.set_page_config(page_title="RAG Chatbot", page_icon="🤖")
    st.title("RAG-based AI Chatbot")

    chatbot = RAGChatbot()

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat messages from history on app rerun
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # React to user input
    if prompt := st.chat_input("Ask me anything about your documents..."):
        # Display user message in chat message container
        st.chat_message("user").markdown(prompt)
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Retrieve relevant documents
        with st.spinner("Retrieving relevant information..."):
            relevant_docs = chatbot.retrieve_relevant_docs(prompt)

        if relevant_docs:
            # Generate response
            with st.spinner("Generating response..."):
                response = chatbot.generate_response(prompt, relevant_docs)

            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(response)
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": response})
        else:
            response = "I couldn't find relevant information in the documents to answer your question."
            with st.chat_message("assistant"):
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})

if __name__ == "__main__":
    main()
