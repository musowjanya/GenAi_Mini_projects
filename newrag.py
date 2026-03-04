import os
from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace
load_dotenv()
os.getenv("HF_TOKEN")

from langchain_huggingface.embeddings import HuggingFaceEmbeddings
     
from langchain_huggingface import HuggingFaceEndpoint
from langchain_huggingface import ChatHuggingFace
from langchain_core.documents import Document

     
import os, getpass
     
# os.environ['HF_TOKEN'] = getpass.getpass('Enter HF Token: ')

from langchain_community.vectorstores import FAISS
     
plain_texts = [
    "LangChain helps build RAG applications.",
    "RAG stands for Retrieval Augmented Generation.",
    "FAISS is used for vector similarity search."
]

documents = [Document(page_content=text) for text in plain_texts]
     
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
     
vectorstore = FAISS.from_documents(documents, embeddings)
retriever = vectorstore.as_retriever()
     
model="openai/gpt-oss-20b"
llm = ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id=model))
     
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
     
# Define a prompt template
template = """Given the following context and a question, generate a concise answer based solely on the provided context. If the answer cannot be found in the context, respond with "I don't know."

Context:
{context}

Question: {question}
Concise Answer:
"""

prompt = ChatPromptTemplate.from_template(template)
     
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)
     
retrv_chain = retriever | format_docs
     
rag_chain = (
    {"context": retrv_chain, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
     
query = "what does RAG stands for?"
result = rag_chain.invoke(query)

print("Answer:\n", result)