import streamlit as st

#st.title("My Streamlit")
inp=st.text_input("enter something")
bt=st.button("click Here")
if bt:

    st.write(inp)
