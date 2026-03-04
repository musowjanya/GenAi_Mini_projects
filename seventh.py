from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
#from langchain_community.chat_message_histories import ChatMessageHistory


#cht
store={}
store['david']=ChatMessageHistory()
store['david'].add_user_message('what is spoken in france?')
store['david'].add_ai_message('french HaHa')
store['david'].add_user_message('what is spoken in germany?')
store['john']=ChatMessageHistory() # used for registering a user 
store['john'].add_user_message('what is famous food in germany')

print(store)