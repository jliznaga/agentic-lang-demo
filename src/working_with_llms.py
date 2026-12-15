from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage

load_dotenv()

def demo_init_chat_model():
    chat_model = init_chat_model(model="gpt-4o-mini", temperature=0.7, streaming=True, max_retries=3)
    response = chat_model.invoke([SystemMessage(content="You are a helpful assistant."), HumanMessage(content="What is the capital of France?")])
    
    print(response.content)


def execise_multi_model():
    """
    EXCERCISE: 
    1. Take a question and a list of models names
    2. Gets responses from each model
    3. Returns a dict of {model_name": "response}

    """

    models = [
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-4o-2024-08-06",
        "gpt-4o-2024-08-06"]

    question = "What is the capital of France?"

    responses = {}
    for model in models:
        chat_model = init_chat_model(model=model, temperature=0.7, streaming=True, max_retries=3)
        response = chat_model.invoke([SystemMessage(content="You are a helpful assistant."), HumanMessage(content=question)])
        responses[model] = response.content
    return responses
if __name__ == "__main__":
    # demo_init_chat_model()
    multi_model_responses = execise_multi_model()
    print(multi_model_responses)