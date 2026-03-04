from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama   # local LLM (optional)

# -------------------------------
# STEP 1: Sample documents
# -------------------------------
texts = [
    "LangChain helps developers build LLM applications.",
    "FAISS is used for vector similarity search.",
    "Chat history must be manually maintained in LangChain.",
    "Retrievers are used in RAG pipelines.",
    "Embeddings convert text into vectors."
]

# -------------------------------
# STEP 2: Free embeddings (NO API)
# -------------------------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -------------------------------
# STEP 3: Create FAISS DB
# -------------------------------
db = FAISS.from_texts(texts, embeddings)
retriever = db.as_retriever()

# -------------------------------
# STEP 4: Prompt template
# -------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "Use the context to answer."),
    ("human", "{question}\n\nContext:\n{context}")
])

# -------------------------------
# STEP 5: Simple local LLM (optional)
# If no Ollama, we will simulate answer
# -------------------------------

def fake_llm(context, question, history):
    # simple response without API
    return f"Based on context: {context}\nAnswer: {question}"

# -------------------------------
# STEP 6: Chat memory
# -------------------------------
history = []

def ask(question):
    global history

    docs = retriever.invoke(question)
    context = "\n".join([d.page_content for d in docs])

    history.append(HumanMessage(content=question))

    # LLM response (replace with real LLM later)
    answer = fake_llm(context, question, history)

    history.append(AIMessage(content=answer))
    return answer

# -------------------------------
# TEST CHAT
# -------------------------------
print("User: What is FAISS?")
print("AI:", ask("What is FAISS?"))

print("\nUser: What did I ask earlier?")
print("AI:", ask("What did I ask earlier?"))

print("\nUser: How does LangChain help?")
print("AI:", ask("How does LangChain help?"))
