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

def demo_batch_execution():
    """
    This function demonstrates batch execution of a chain of LangChain.
    """
    prompt = ChatPromptTemplate.from_template("Translate to french: {text}")
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    parser = StrOutputParser()
    
    chain = prompt | model | parser

    # Batch execution
    inputs = [{"text": "Hello, how are you?"}, {"text": "What is the capital of France?"}]
    responses = chain.batch(inputs)
    for input, response in zip(inputs, responses):
        print(f"Input: {input['text']}\nOutput: {response}\n")
        
    return responses

def demo_streaming():
    """
    This function demonstrates streaming of a chain of LangChain.
    """
    prompt = ChatPromptTemplate.from_template("Write a haiku about: {topic}")
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    parser = StrOutputParser()
    
    chain = prompt | model | parser

    # Streaming execution
    print("Streaming execution:")
    for chunk in chain.stream({"topic": "nature"}):
        print(chunk, end="", flush=True)
    print()

def demo_schema_inspection():    
    """
    This function demonstrates schema inspection of a chain of LangChain.
    """
    prompt = ChatPromptTemplate.from_template("Translate to french: {text}")
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
    parser = StrOutputParser()
    
    chain = prompt | model | parser
    
    input_schema = chain.input_schema.model_json_schema()
    output_schema = chain.output_schema.model_json_schema()
    print(f"Input schema: {input_schema}")
    print(f"Output schema: {output_schema}")
   

if __name__ == "__main__":
    # print(demo_basic_chain())
    # print(demo_batch_execution())
    # demo_streaming()
    demo_schema_inspection()