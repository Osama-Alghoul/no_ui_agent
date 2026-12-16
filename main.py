import os

from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool

load_dotenv()


class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


llm = ChatOpenAI(
    model=os.getenv("LLM_MODEL", "gpt-oss-120b"),
    base_url=os.getenv("LLM_BASE_URL"),
    api_key=os.environ["LLM_API_KEY"],
)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Step 1: the agent researches with tools. It is not asked for JSON here, because
# gpt-oss on Groq then tries to call a non-existent "JSON" tool and the request fails.
research_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use the search tool to gather information.
            Write a thorough answer and include the URLs of the sources you used.
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
)

# Step 2: a separate call, with no tools, turns the research into ResearchResponse.
format_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Convert the research below into this format and provide no other text:
            {format_instructions}
            """,
        ),
        (
            "human",
            "Query: {query}\n\nTools used: {tools_used}\n\nResearch:\n{research}",
        ),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools = [search_tool, wiki_tool, save_tool]

agent = create_tool_calling_agent(llm=llm, prompt=research_prompt, tools=tools)

agent_executor = AgentExecutor(
    agent=agent, tools=tools, verbose=True, return_intermediate_steps=True
)
query = input("What can I help you with: ")
raw_response = agent_executor.invoke({"query": query})

research = raw_response.get("output")
if isinstance(research, list):  # Anthropic-style content blocks
    research = research[0]["text"]
tools_used = sorted({action.tool for action, _ in raw_response["intermediate_steps"]})

try:
    structured_response = (format_prompt | llm | parser).invoke(
        {
            "query": query,
            "tools_used": ", ".join(tools_used) or "none",
            "research": research,
        }
    )
    print(structured_response)
except Exception as e:
    print("Error parsing response", e, "Raw Response - ", raw_response)
