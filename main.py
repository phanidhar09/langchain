import os
import sys


from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch, TavilyMap
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from tavily import TavilyClient

tavily = TavilyClient()

@tool
def search(query: str)->str:
    """
    Tool whcih search the internet

    Args:
        search the Query
    Returns:
        The search
    """
    print(f"Searching {query}")
    return tavily.search(query=query)

llm=ChatGroq(model="openai/gpt-oss-20b")
tools=[search]
agent= create_agent(model=llm, tools=tools)


def main():
    print("Hello from tavily!")
    result= agent.invoke({"messages":[HumanMessage(content="Top 3 job postings posted within last 1 hr in linkedin in DFW area for Data Engineer with specialized in snowflake, databricks for associate role")]})
    print(result["messages"][-1].content)

if __name__ == "__main__":
    main()
