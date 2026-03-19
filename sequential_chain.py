from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

load_dotenv()

prompt1 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that explains complex research papers in simple terms."),
    ("human", "Give me 5 interesting facts about {topic}.")
])

prompt2 = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that summarizes text."),
    ("human", "Generate a 5 point summary from the following text:\n{text}")
])

lm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0.7,
    max_tokens=512
)

parser = StrOutputParser()

chain = prompt1 | lm | parser | prompt2 | lm | parser

result = chain.invoke({"topic": "Artificial Intelligence"})

print(result)

chain.get_graph().print_ascii()