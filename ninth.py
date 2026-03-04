from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

prompt= ChatPromptTemplate.from_messages([
    ("system","tou are heplful assistant"),
    MessagesPlaceholder(variable_name="history"),
    ("human","{input}")
])

model="openai/gpt-oss-20b"
llm_hf=ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id=model))

chain= prompt | llm_hf

from langchain_community.chat_message_histories.in_memory import ChatMessageHistory

store={}
def get_session_history(session_id:str):
    if session_id not in store:
        store[session_id]=ChatMessageHistory()
    return store[session_id]

from langchain_core.runnables.history import RunnableWithMessageHistory
superchain=RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

response1=superchain.invoke(
    {"input": "hi, my name is david"},config={"configurable":{"session_id":"david"}}
)

response2=superchain.invoke(
    {"input": "what is my name ?"},config={"configurable":{"session_id":"david"}}
)

print(response2.content)
