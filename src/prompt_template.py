from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain.chat_models import init_chat_model

load_dotenv()

from langchain_openai import ChatOpenAI

# model = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

# prompt = ChatPromptTemplate.from_template("Tell me a {adjective} joke about {topic}.")

# messages = prompt.format_messages(adjective="funny", topic="chickens")

# print(messages)


# # multi-message templates
# prompt = ChatPromptTemplate.from_messages([
#     ("system", "You are a helpful assistant that translates {source_language} to {target_language}."),
#     ("user", "Translate the following sentence: {sentence}"),
# ])

# messages = prompt.format_messages(source_language="English", target_language="French", sentence="I love programming.")

# model = init_chat_model(model="gpt-4o-mini", temperature=0.0)
# response = model.invoke(messages)

# print(response.content)





from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage, ChatMessage
messages = [
    SystemMessage(content="You are a helpful assistant that translates {source_language} to {target_language}."),
    HumanMessage(content="Translate the following sentence: {sentence}"),
    AIMessage(content="The translation of the sentence is: {translation}"),
    ToolMessage(
        content="The translation of the sentence is: {translation}",
        tool_call_id="call_translation_1",
    ),
    ChatMessage(
        role="user",
        content="The translation of the sentence is: {translation}",
    ),
]

# Fewshot example
from langchain_core.prompts import FewShotChatMessagePromptTemplate

examples = [
    {"input": "I love programming.", "output": "J'aime programmer."},
    {"input": "Good morning.", "output": "Bonjour."},
    {"input": "How are you?", "output": "Comment allez-vous ?"},
]

example_prompt = ChatPromptTemplate.from_messages([
    ("human", "{input}"),
    ("ai", "{output}"),
])

few_shot_prompt = FewShotChatMessagePromptTemplate(
    example_prompt=example_prompt,
    examples=examples,
)

final_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that translates {source_language} to {target_language}."),
    few_shot_prompt,
    ("human", "{input}"),
])

model = init_chat_model(model="gpt-4o-mini", temperature=0.0)
response = model.invoke(
    final_prompt.format_messages(
        source_language="English",
        target_language="French",
        input="I love programming.",
    )
)

print(response.content)

# Reusable prompt templates

system_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a {role}"),
])

human_prompt = ChatPromptTemplate.from_messages([
    ("human", "{question}"),
])

final_prompt = system_prompt + human_prompt

messages = final_prompt.format_messages(role="helpful assistant", question="What is the capital of France?")

print(messages)