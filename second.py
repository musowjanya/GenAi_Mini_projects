import os
from dotenv import load_dotenv
load_dotenv()

print(os.getenv('HF_TOKEN'))

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace

model= "openai/gpt-oss-20b"
hflm=ChatHuggingFace(llm=HuggingFaceEndpoint(repo_id=model))

#result=hflm.invoke("what is spoken in germany?")

import streamlit as st
inp=st.text_input("enter anything")
bt=st.button("Submit")

if bt:
    result=hflm.invoke(inp)
    st.write(result.content)

