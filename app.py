from flask import Flask, render_template, request
from src.helper import download_hugging_face_embeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_openai import OpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
from src.prompt import system_prompt
import os
import random
import re
from src.prompt import clarification_messages


# Setup Flask
app = Flask(__name__)

# Load environment variables
load_dotenv()
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY

# Load embeddings
embeddings = download_hugging_face_embeddings()

# Load ChromaDB Vector Store (persistent)
db = Chroma(
    persist_directory="./chroma_store",
    embedding_function=embeddings,
    collection_name="airport_chatbot_chunks"
)

db.persist()

# Build retriever and RAG chain
retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": 3})
llm = OpenAI(temperature=0.4, max_tokens=500)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# Routes
@app.route("/")
def index():
    return render_template("chatbot.html")  


@app.route("/get", methods=["POST"])
def chat():
    msg = request.form["msg"].strip()
    response = rag_chain.invoke({"input": msg})
    raw_answer = response.get("answer", "").strip()


    
    #  Clarification logic using messages from prompt.py
    if len(msg.split()) <= 3 and not msg.endswith("?"):
        return random.choice(clarification_messages)  
    

    lines = raw_answer.splitlines()
    cleaned_lines = []

    for i, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        
        #  Remove "System:" prefix if present
        if line.lower().startswith("system:"):
            line = line[7:].strip()
            
        #  Remove stray punctuation-only lines like "?", ",", or "...", only on first line
        if i == 0 and (re.match(r"^[\?\.,\-–—:]+$", line) or len(line.split()) <= 2 and line.endswith("?")):
            continue

        #  Avoid repeating user's exact query
        if line.lower() == msg.lower():
            continue

        cleaned_lines.append(line)

    #  Final cleanup: remove any stray punctuation at very beginning
    final_answer = " ".join(cleaned_lines).strip()
    final_answer = re.sub(r"^[\?\.,\-–—:]+\s*", "", final_answer)  #  Extra safety

    return final_answer


# Run the app
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)
