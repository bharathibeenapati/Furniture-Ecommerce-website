import os
from pathlib import Path

from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"


# --------------------------------------------------
# 2. Load environment variables
# --------------------------------------------------

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Add it to the .env file."
    )


# --------------------------------------------------
# 3. Local embedding model
# --------------------------------------------------

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# --------------------------------------------------
# 4. ChromaDB
# --------------------------------------------------

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = chroma_client.get_or_create_collection(
    name="rag_knowledge_base"
)


# --------------------------------------------------
# 5. Groq client
# --------------------------------------------------

groq_client = Groq(
    api_key=GROQ_API_KEY
)


# --------------------------------------------------
# 6. Load documents
# --------------------------------------------------

def load_documents():
    """
    Read .txt files from docs/
    and split them into simple paragraph chunks.
    """

    documents = []

    for file_path in sorted(DOCS_DIR.glob("*.txt")):

        text = file_path.read_text(
            encoding="utf-8"
        ).strip()

        # Split document into paragraphs
        paragraphs = [
            p.strip()
            for p in text.split("\n\n")
            if p.strip()
        ]

        for index, paragraph in enumerate(paragraphs):

            documents.append(
                {
                    "id": f"{file_path.stem}-{index}",
                    "text": paragraph,
                    "source": file_path.name,
                }
            )

    return documents


# --------------------------------------------------
# 7. Build vector store
# --------------------------------------------------

def build_vector_store():
    """
    Create/update embeddings in ChromaDB.
    """

    documents = load_documents()

    if not documents:
        raise ValueError(
            f"No .txt documents found in {DOCS_DIR}"
        )

    ids = [
        doc["id"]
        for doc in documents
    ]

    texts = [
        doc["text"]
        for doc in documents
    ]

    metadatas = [
        {
            "source": doc["source"]
        }
        for doc in documents
    ]

    # Generate embeddings locally
    embeddings = embedding_model.encode(
        texts
    ).tolist()

    # Upsert documents into ChromaDB
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    print(
        f"Indexed {len(documents)} document chunks."
    )


# --------------------------------------------------
# 8. Retrieve relevant context
# --------------------------------------------------

def retrieve_context(question, top_k=3):
    """
    Retrieve the most semantically relevant
    document chunks.
    """

    query_embedding = embedding_model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
    )

    documents = results.get(
        "documents",
        [[]]
    )[0]

    metadatas = results.get(
        "metadatas",
        [[]]
    )[0]

    context_parts = []

    for document, metadata in zip(
        documents,
        metadatas
    ):

        context_parts.append(
            f"Source: {metadata.get('source', 'unknown')}\n"
            f"{document}"
        )

    return "\n\n".join(context_parts)


# --------------------------------------------------
# 9. Ask Groq LLM
# --------------------------------------------------

def ask_llm(question, context):
    """
    Generate an answer using retrieved context.
    """

    prompt = f"""
You are a helpful RAG assistant.

Answer the user's question using ONLY the supplied context.

If the context does not contain enough information, say:

"I don't have enough information in the knowledge base."

Context:
{context}

Question:
{question}

Answer clearly and concisely.
"""

    response = groq_client.chat.completions.create(

        # Updated Groq model
        model="openai/gpt-oss-20b",

        messages=[
            {
                "role": "system",
                "content": prompt
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )

    return response.choices[0].message.content


# --------------------------------------------------
# 10. Main chatbot
# --------------------------------------------------

def main():

    # Build/update vector database
    build_vector_store()

    print("\nRAG chatbot is ready.")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        # Exit condition
        if question.lower() in {
            "exit",
            "quit"
        }:
            print("Goodbye!")
            break

        # Ignore empty input
        if not question:
            continue

        # Retrieve relevant documents
        context = retrieve_context(question)

        if not context:

            print(
                "Assistant: "
                "I don't have enough information "
                "in the knowledge base."
            )

            continue

        # Ask LLM
        answer = ask_llm(
            question,
            context
        )

        print(
            f"Assistant: {answer}"
        )

        # Show retrieved context
        print("\nRetrieved context:")
        print(context)

        print("\n" + "-" * 70)


# --------------------------------------------------
# 11. Run application
# --------------------------------------------------

if __name__ == "__main__":
    main()