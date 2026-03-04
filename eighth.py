from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
#from langchain_community.chat_message_histories import ChatMessageHistory

store={}

def get_history(user:str):
    if user not in store:
        store[user]=ChatMessageHistory()
    return store[user]

get_history("david").add_user_message("this is a test")
get_history("david").add_ai_message("this is a response")
get_history("david").add_user_message("another session test")
get_history("john").add_user_message("another session response")
#print(store)

