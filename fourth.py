import os
from dotenv import load_dotenv
load_dotenv()
os.getenv("HF_TOKEN")

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate 
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser

model="openai/gpt-oss-20b"
llmhf=ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id=model))

prompt=ChatPromptTemplate.from_template(
    "explain {topic} in one sentence, formatted as a JSON object with a single key named 'explan'."
)
jsonop=JsonOutputParser()
chain=prompt | llmhf | jsonop
result=chain.invoke({'topic':'what is quantum computing?'})
print(result)
print(result['explan'])