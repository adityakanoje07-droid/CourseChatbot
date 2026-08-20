import os
import chromadb
from dotenv import load_dotenv
from chromadb.utils import embedding_functions
from flask import Flask, render_template, request, jsonify

# Gemini API
from google import genai
from google.genai import types

load_dotenv()  # Load environment variables from .env file

app = Flask(__name__)


# =====================================================================
# ChromaDB Configuration
# =====================================================================

CHROMA_KEY = os.getenv("CHROMA_API_KEY")
CHROMA_TENANT = os.getenv("CHROMA_TENANT")
CHROMA_DB = os.getenv("CHROMA_DATABASE")

# Initialize CloudClient with explicit configurations
chroma_client = chromadb.CloudClient(
    cloud_host="api.trychroma.com",
    cloud_port=443,
    api_key=CHROMA_KEY,
    tenant=CHROMA_TENANT,
    database=CHROMA_DB
)


# =====================================================================
# Gemini API Configuration
# =====================================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=GEMINI_API_KEY)

MODEL_NAME = "gemini-2.5-flash"


# =====================================================================
# Helper Functions
# =====================================================================

def extract_course_code(text):
    """Extract a likely course code from the user's query."""
    import re

    pattern = re.compile(r"\b([A-Za-z]{2,4})\s*(\d{2,4}[A-Za-z]?)\b")
    match = pattern.search(text)

    if match:
        return (match.group(1) + match.group(2)).upper()

    return None


def retrieve_course_info(user_query):
    """Semantic Retrieval Engine: Fetches relevant course documents from ChromaDB."""

    chroma_db_dir = "chroma_storage"

    if not os.path.exists(chroma_db_dir):
        print("⚠️ Chroma DB folder missing! Run ingest.py first.")
        return ""

    try:
        chroma_client = chromadb.PersistentClient(path=chroma_db_dir)

        default_ef = embedding_functions.DefaultEmbeddingFunction()

        collection = chroma_client.get_collection(
            name="course_syllabi",
            embedding_function=default_ef
        )

        combined_context = ""

        course_code = extract_course_code(user_query)

        # -------------------------------------------------------------
        # Search using course code
        # -------------------------------------------------------------

        if course_code:
            print(f"🔎 Detected course code for filter: {course_code}")

            results = collection.query(
                query_texts=[user_query],
                n_results=5,
                where={"course_code": course_code}
            )

            if results and results.get("documents") and results["documents"][0]:

                combined_context += (
                    "\n--- Retrieved Course-specific Documents ---\n"
                )

                for doc in results["documents"][0]:
                    combined_context += f"{doc}\n"

                return combined_context

        # -------------------------------------------------------------
        # Fallback semantic search
        # -------------------------------------------------------------

        results = collection.query(
            query_texts=[user_query],
            n_results=4
        )

        if results and results.get("documents"):

            combined_context += (
                "\n--- Retrieved Relevant Course Documents ---\n"
            )

            for doc in results["documents"][0]:
                combined_context += f"{doc}\n"

        return combined_context

    except Exception as e:

        print(f"Error querying ChromaDB: {e}")

        return ""


# =====================================================================
# Flask Routing Layer
# =====================================================================

@app.route("/")
def home():
    """Serves the front-end chat webpage interface."""

    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    """Core RAG Pipeline execution endpoint."""

    user_data = request.json

    user_query = user_data.get("message", "")

    if not user_query:
        return jsonify({
            "response": "Please enter a valid question."
        })


    # =================================================================
    # STEP 1: Query Optimization
    # =================================================================

    try:

        routing_instruction = """
You are an intent classifier and database search optimizer.

If the user is saying hello or small talk, reply exactly with:

GREETING

If the user is asking about a course, reply with just the query
that has to be used in searching and nothing else.

We want to embed and use the query to search in the vector DB
where the course information is embedded.

Use the course code and/or other keywords that the user provides
to create a query for the vector DB so that we are able to
accurately retrieve the relevant course information.

Do not make up any course codes yourself.

Provide variations of the code if necessary, with and without
spaces, plus topic keywords to optimize vector search.

If the user asks for a department, class type, or credit details,
still produce a query using the subject keywords.

Prefer exact course code matches when present, but include
fallback keywords when the code alone may not be enough.

If the question contains a strong course-related phrase,
output that phrase plus the normalized code.
"""

        routing_check = client.models.generate_content(

            model=MODEL_NAME,

            contents=user_query,

            config=types.GenerateContentConfig(
                system_instruction=routing_instruction,
                temperature=0.1,
                max_output_tokens=512
            )
        )

        intent_result = routing_check.text.strip()

    except Exception as e:

        print(
            f"Routing expansion failed, "
            f"fallback to raw query. Error: {e}"
        )

        intent_result = user_query


    # =================================================================
    # STEP 2: Handle Greetings
    # =================================================================

    if "GREETING" in intent_result:

        try:

            greeting_instruction = """
You are a friendly university Course Chatbot.

Greet the student nicely and ask how you can help them
with their curriculum questions today.

Do not mention specific courses yet.
"""

            response = client.models.generate_content(

                model=MODEL_NAME,

                contents=user_query,

                config=types.GenerateContentConfig(
                    system_instruction=greeting_instruction,
                    temperature=0.7,
                    max_output_tokens=256
                )
            )

            return jsonify({
                "response": response.text
            })

        except Exception as e:

            return jsonify({
                "response": f"Error: {str(e)}"
            })


    # =================================================================
    # STEP 3: Retrieval & Augmentation
    # =================================================================

    print(
        f"🔍 Optimised Query passed to ChromaDB: "
        f"'{intent_result}'"
    )

    retrieved_context = retrieve_course_info(intent_result)

    print(
        f"📄 Retrieved Context:\n"
        f"{retrieved_context}"
    )


    # =================================================================
    # STEP 4: Final Answer Generation
    # =================================================================

    try:

        final_instruction = f"""
You are a helpful university Course Chatbot.

Use the provided context containing the relevant course
reviews and syllabus documents to answer the student's
question accurately.

Rely strictly on the text facts provided.

Do not invent information.

If the answer cannot be found in the context, say:

"I don't have that information."

CONTEXT:

{retrieved_context}
"""

        response = client.models.generate_content(

            model=MODEL_NAME,

            contents=user_query,

            config=types.GenerateContentConfig(
                system_instruction=final_instruction,
                temperature=0.3,
                max_output_tokens=2048
            )
        )

        bot_reply = response.text

    except Exception as e:

        bot_reply = (
            f"Error communicating with Gemini engine: {str(e)}"
        )


    return jsonify({
        "response": bot_reply
    })


# =====================================================================
# Run Flask Application
# =====================================================================

if __name__ == "__main__":
    app.run(debug=True)
