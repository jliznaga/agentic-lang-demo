from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI


load_dotenv()

def demo_basic_chain():
    """
    This function demonstrates a basic chain of LangChain using LCEL (LangChain Expression Language) and runnables.
    """
    prompt = ChatPromptTemplate.from_template("You are a helpful assistant. Answer in one sentence: {question}")
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    parser = StrOutputParser()


    # Compose with pipe operator (LCEL)
    chain = prompt | model | parser

    # Run the chain 
    response = chain.invoke({"question": "What is Langchain?"})
    print(response)

    return chain

if __name__ == "__main__":
    print(demo_basic_chain())