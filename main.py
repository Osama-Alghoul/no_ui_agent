import os

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import ChatOutputParser

load_dotenv()


class ResaResponse(BaseModel):
    tpoic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "gpt-oss-120b"),
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.environ["LLM_API_KEY"],
)
response = llm.invoke("Hello, how are you?")
print(response)
