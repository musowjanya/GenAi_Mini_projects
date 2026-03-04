import os
from dotenv import load_dotenv
load_dotenv()
os.getenv("HF_TOKEN")

from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

wikirep = wiki_tool.invoke({"query":"AI agents"})
print(wikirep)

llm = ChatHuggingFace(HuggingFaceEndpoint(repo_id = 'openai/gpt-oss-20b'))

# HuggingFace LLM
# llm = ChatHuggingFace(
#     llm=HuggingFaceEndpoint(
#         repo_id="mistralai/Mistral-7B-Instruct-v0.2",
#         huggingfacehub_api_token=os.getenv("HF_TOKEN"),
#         task="text-generation"
#     )
# )

tools=[wiki_tool]
llm_with_tools=llm.bind_tools([wiki_tool])
result=llm_with_tools.invoke("hello world")
print(result)

result2=llm_with_tools.invoke("who invented internet?")
print(f"result2 is {result2}")