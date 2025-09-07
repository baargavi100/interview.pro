from flask import Flask, request, jsonify
from langchain_community.vectorstores.pgvector import PGVector
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain.chains import RetrievalQA

app = Flask(__name__)

# === Embedding & LLM ===
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
llm = OllamaLLM(model="tinyllama")  # lightweight model for low memory

# === Render PostgreSQL connection string ===
CONNECTION_STRING = "postgresql://interview_db_7hom_user:HARy18fzWfJsvgVVMOrFVoL9c26eTv68@dpg-d2ukrrjuibrs73fp9d10-a.singapore-postgres.render.com/interview_db_7hom"

# === PGVector setup ===
vectorstore = PGVector(
    collection_name="interview_analytics",
    connection_string=CONNECTION_STRING,
    embedding_function=embedding,
)

retriever = vectorstore.as_retriever()

# === RetrievalQA chain ===
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    return_source_documents=True,
)

# === API route ===
@app.route("/ask", methods=["POST"])
def ask():
    data = request.json
    query = data.get("query")
    if not query:
        return jsonify({"error": "No query provided"}), 400

    try:
        result = qa.invoke(query)
        answer = result["result"]
        sources = [doc.metadata.get("source", "Unknown") for doc in result["source_documents"]]
        return jsonify({"answer": answer, "sources": sources})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
