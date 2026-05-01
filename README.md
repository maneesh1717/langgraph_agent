# LangGraph Agent - Step by Step

## 1. **Define State**
Create a `TypedDict` to hold the agent's data (messages, tools, etc.). The state flows through the graph.
```python
class State(TypedDict):
    messages: Annotated[list, add_messages]  # Stores conversation history
```

## 2. **Initialize LLM**
Set up the language model that will make decisions and generate responses.
```python
llm = init_chat_model("openai:gpt-4o")
```

## 3. **Create Tools**
Define tools the agent can use to accomplish tasks.
```python
@tool
def get_stock_price(symbol: str) -> float:
    # Tool implementation
    return price
```

## 4. **Bind Tools to LLM**
Connect the tools to the LLM so it knows it can call them.
```python
llm_with_tools = llm.bind_tools(tools)
```

## 5. **Create Graph Nodes**
Define nodes (functions) that perform actions:
- **Chatbot node**: Calls the LLM to decide what to do
- **Tools node**: Executes the tools the LLM requested

```python
def chatbot(state: State):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

builder.add_node("chatbot", chatbot)
builder.add_node("tools", ToolNode(tools))
```

## 6. **Define Graph Edges**
Connect nodes with conditional logic:
- Start → chatbot (always)
- chatbot → tools (if LLM calls a tool) OR → END (if done)
- tools → chatbot (loop back to continue)

```python
builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", tools_condition)  # Routes based on LLM output
builder.add_edge("tools", "chatbot")
```

## 7. **Compile & Add Memory**
Build the executable graph and add memory for multi-turn conversations.
```python
graph = builder.compile(checkpointer=memory)
```

## 8. **Execute with Thread ID**
Run the agent with a unique thread ID to maintain conversation history.
```python
config = {'configurable': {'thread_id': '1'}}
state = graph.invoke({"messages": [{"role": "user", "content": msg}]}, config=config)
```

## Flow Summary
```
User Message → Chatbot (LLM decides) → Should use tool?
                                       ├─ Yes → Execute Tool → Back to Chatbot
                                       └─ No → Return Response to User
```

The agent loops between the LLM and tools until it has enough information to answer the user's question.