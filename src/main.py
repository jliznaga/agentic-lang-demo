from dotenv import load_dotenv
from importlib.metadata import version

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

load_dotenv()

print(f"LangChain Core version: {version('langchain_core')}")
print(f"LangChain OpenAI version: {version('langchain_openai')}")
print(f"LangChain Anthropic version: {version('langchain_anthropic')}")
print(f"LangGraph version: {version('langgraph')}")


def main():
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    response = llm.invoke("What is the capital of France?")
    print(response)

    # llm = ChatAnthropic(model="claude-3-5-sonnet-20240620", temperature=0.0)
    # response = llm.invoke("What is the capital of France?")
    # print(response)

if __name__ == "__main__":
    main()