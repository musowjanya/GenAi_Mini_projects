import os
from dotenv import load_dotenv
load_dotenv()
os.getenv("HF_TOKEN")

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate 

model="openai/gpt-oss-20b"
llmhf=ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id=model))

#llmhf.invoke('what is capital of france?')
prompt=ChatPromptTemplate.from_messages([
    ('system','answer in one word'),
    #('user','what is spoken in france')
    #('ai','french haHa')
    #('user':'what is spoken in germany?')
    #('ai':'german HaHa')
    ('user','{inp}')
])

chain= prompt | llmhf
res=chain.invoke({'inp':'what is the capital of france'}) 
print(res.content)


#output of xml file is in json format. this is json format of data {'first':'data'} 
#to get the output exclusively in string we use parsers    
#scraping is extracting the data from internet