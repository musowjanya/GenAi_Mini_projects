from dotenv import load_dotenv
import os
load_dotenv()
os.getenv('HF_TOKEN')

from langgraph.prebuilt import create_react_agent
from langgraph_supervisor import create_supervisor

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.messages import HumanMessage

from langchain_community.tools import DuckDuckGoSearchRun, DuckDuckGoSearchResults

search=DuckDuckGoSearchRun()
search_op=search.invoke("what is Ai?")
# print(search_op)

llm=ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id='openai/gpt-oss-20b'))

def search_ddgo(query:str):
    """duxkduckgo search"""
    search=DuckDuckGoSearchRun()
    return search.invoke(query)

print(search_ddgo("what are mammals"))

def add(a:float, b:float):
    """adding"""
    return a+b

def multiply(a:float, b:float):
    """multiplying"""
    return a*b

math_agent=create_react_agent(
    model=llm,
    tols=[add,multiply],
    name="mth_agent",
    prompt="youare a math agent, always use one tool at atime"
)