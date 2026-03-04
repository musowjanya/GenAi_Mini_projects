import os
from dotenv import load_dotenv
load_dotenv()
os.getenv("HF_TOKEN")

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
#from langchain_core.prompts import ChatPromptTemplate 
#from langchain_core.output_parsers import StrOutputParser,JsonOutputParser

model="openai/gpt-oss-20b"
llmhf=ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id=model))

ls=[
    SystemMessage(content="please answer not more than one line"),
    ]

ls.append(HumanMessage(content="what is the capital of india?"))

result=llmhf.invoke(ls)
ls.append(AIMessage(content=result.content))
ls.append(HumanMessage(content="what is spoken in india?"))
result=llmhf.invoke(ls)
ls.append(AIMessage(content=result.content))
ls.append(HumanMessage(content="what is famous food in india?"))
result=llmhf.invoke(ls)
ls.append(AIMessage(content=result.content))
ls.append(HumanMessage(content="what was i talking about?"))

result=llmhf.invoke(ls)
print(result.content)