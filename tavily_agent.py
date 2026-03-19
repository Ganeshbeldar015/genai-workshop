import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch
from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-3-flash-lite",
    temperature=0,
    max_output_tokens=512,
)


search_tool = TavilySearch(max_results=3)
tools =[search_tool]

template = """ Answer the following questions as best you can. You have acess to the following tools: 
{tools} 

use the following format:
Questions: the input question you must answer
Thought: you should always think about what to do 
Action: the action to take, should be one of 
[{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input
Begin!

Questions : {input}
Thought: {agent_scratchpad}
"""

custom_promt = ChatPromptTemplate.from_messages(template)

agent = create_react_agent(llm, tools, custom_promt)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True , handle_parsing_errors=True , max_iterations=5)

query = "What are the latest news about AI ?"
response = agent_executor.invoke({"input": query})
print(response["output"])