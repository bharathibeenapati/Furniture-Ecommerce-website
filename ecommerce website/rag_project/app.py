from flask import Flask, render_template, request, jsonify

from rag_project import (
    build_vector_store,
    retrieve_context,
    ask_llm
)


app = Flask(__name__)


# Build/update vector database when Flask starts
build_vector_store()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/ask", methods=["POST"])
def ask():

    data = request.get_json()

    question = data.get("question", "").strip()

    if not question:
        return jsonify({
            "answer": "Please enter a question."
        })

    try:

        # Step 1: Retrieve relevant documents
        context = retrieve_context(question)

        if not context:

            return jsonify({
                "answer": "I don't have enough information in the knowledge base.",
                "context": ""
            })

        # Step 2: Send question + context to Groq
        answer = ask_llm(
            question,
            context
        )

        # Step 3: Return response to browser
        return jsonify({
            "answer": answer,
            "context": context
        })

    except Exception as e:

        return jsonify({
            "answer": f"Error: {str(e)}"
        }), 500


if __name__ == "__main__":

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )