import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace
load_dotenv()
os.getenv("HF_TOKEN")

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFaceEmbeddings


from langchain_core.runnables import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
     

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
     

import os, getpass
     
# os.environ["OPENAI_API_KEY"] = getpass.getpass()      # can be replace by Ollama settings
model="openai/gpt-oss-20b"
llm = ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id=model))
     
texts = [
    "LangChain helps developers build LLM applications.",
    "FAISS is used for vector similarity search.",
    "Chat history must be manually maintained in LangChain 1.1.",
    "Retrievers are used in RAG pipelines.",
    "OpenAI embeddings create vector representations."
]
embeddings = HuggingFaceEmbeddings()
     
db = FAISS.from_texts(texts, embeddings)
     
retriever = db.as_retriever()
     
prompt = ChatPromptTemplate.from_messages([
    ("system", "Use the retrieved context to answer the user."),
    ("human", "{question}\n\nContext:\n{context}")
])
     
chain = prompt | llm
     
history = []   # store HumanMessage + AIMessage objects
     
def ask(question):
    global history

    # Retrieve context documents
    docs = retriever.invoke(question)
    context = "\n".join([d.page_content for d in docs])

    # Add human message to history
    history.append(HumanMessage(content=question))

    # Run the RAG chain
    response = chain.invoke({
        "context": context,
        "messages": history,
        "question": question
    })

    # Add AI reply to history
    history.append(AIMessage(content=response.content))

    return response.content
     

print("User: What is FAISS?")
print("AI:", ask("What is FAISS?"))

print("\nUser: What did I ask earlier?")
print("AI:", ask("What did I ask earlier?"))

print("\nUser: How does LangChain handle memory?")
print("AI:", ask("How does LangChain handle memory?"))