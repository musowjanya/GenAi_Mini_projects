from dotenv import load_dotenv
import os
load_dotenv()
os.getenv('HF_TOKEN')

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_core.messages import HumanMessage


# Wikipedia Tool
api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

wikirep = wiki_tool.invoke({"query": "AI agents"})
print(wikirep)

# HuggingFace LLM
llm = ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.2",
        huggingfacehub_api_token=os.getenv("HF_TOKEN"),
        task="text-generation"
    )
)

tools = [wiki_tool]

from langgraph.prebuilt import create_react_agent
from langchain.agents import create_agent
#llm.bind_tools([tools])
agent = create_react_agent(llm, tools)

#res = agent.invoke({"messages": [HumanMessage(content = "Hi!")]})
#print(res)

resp = agent.invoke({"messages":[HumanMessage(content = "What is agentic AI ?")]})
print(resp)