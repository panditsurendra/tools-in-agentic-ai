from langchain.tools import tool


@tool #decorator for creating tool 
def get_greeting(name : str) -> str: #type hints
    """Generate a greeting message for a user""" #docstring

    return f"Hello {name}, Welcome to the AI world"


# When you use @tool, your function is no longer a normal Python function.

# 👉 It becomes a Tool object with extra capabilities like:

# .invoke()
# .name
# .description
# .args
# .invoke() is the standard way to execute a tool


result = get_greeting.invoke({"name":"akarsh"})
print(result)

print(get_greeting.name)
print(get_greeting.description)
print(get_greeting.args)
