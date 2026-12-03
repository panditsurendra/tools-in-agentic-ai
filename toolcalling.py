from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain.tools import tool 
from langchain_core.messages import HumanMessage
from rich import print 

#1 creating a tool 

@tool
def get_text_length(text: str) -> int:
    """Returns the number of character in a given text"""
    return len(text)

tools = {
    "get_text_length" : get_text_length
}

llm = ChatMistralAI(model = "mistral-small-2506")


#tool binding 
llm_with_tool = llm.bind_tools([get_text_length])

# result = llm.invoke("hell0 ")
# result2 = llm_with_tool.invoke(  "hello00 ")

# print(result)

# print("\n\n")

# print(result2) # for this input token will be more as comparing to the previous one as it will also include the tool description in the prompt.

# # --------------------------------------------------------------- TOOL CALLING ---------------------------------------------------------------
# ## NOTE THAT : llm will call the tool or not , is totally dependent on the input prompt. If the prompt is such that it requires the tool to answer the question, then only the tool will be called. Otherwise, it will not be called.
# result = llm.invoke("Return the number of characters in this text : hello how are you ?")
# result2 = llm_with_tool.invoke("Return the number of characters in this text : hello how are you ?")

# print(result)

# print("\n\n")

# print(result2)
# print(result2.tool_calls)
# print(result2.tool_calls[0])




# print(get_text_length.invoke({'text': 'hello how are you ?'}))
# print(get_text_length.invoke({'name': 'get_text_length', 'args': {'text': 'hello how are you ?'}, 'id': 'yWefLwFIJ', 'type': 'tool_call'})) # this will print with proper tollmessage format




message = []
prompt = input("You: ")
query = HumanMessage(prompt)
message.append(query)

result = llm_with_tool.invoke(message)

message.append(result)

if result.tool_calls:
    tool_name = result.tool_calls[0]["name"]
    tool_message = tools[tool_name].invoke(result.tool_calls[0])
    message.append(tool_message)
    print(message)
   

result = llm_with_tool.invoke(message)
print(result.content)
