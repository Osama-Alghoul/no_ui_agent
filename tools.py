from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import Tool
from ddgs import DDGS
from datetime import datetime

SEARCH_TIMEOUT = 30  # seconds; ddgs defaults to 5, too short on slow connections
# Other backends time out or return redirect links without real URLs on this network.
SEARCH_BACKENDS = "bing"
SEARCH_ATTEMPTS = 3  # Bing intermittently returns no results; retry before giving up


def save_to_txt(data: str, filename: str = "research_output.txt"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Research output saved to {filename}."


save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Save text to a file.",
)


def web_search(query: str) -> str:
    error = None
    for _ in range(SEARCH_ATTEMPTS):
        try:
            results = DDGS(timeout=SEARCH_TIMEOUT).text(
                query, backend=SEARCH_BACKENDS, max_results=8
            )
        except Exception as e:
            error = e
            continue
        lines = []
        for r in results:
            href = r.get("href", "")
            # Skip ads and relative redirect links: they are useless as sources.
            if not href.startswith("http") or "bing.com/aclick" in href:
                continue
            lines.append(f"{r.get('title', '')}\n{href}\n{r.get('body', '')}")
        if lines:
            return "\n\n".join(lines[:5])
    # Return the problem to the agent instead of crashing the whole run.
    reason = f"{type(error).__name__}: {error}" if error else "no usable results"
    return f"Search failed ({reason}). Try a different query or answer from existing knowledge."


search_tool = Tool(
    name="search",
    func=web_search,
    description="Search the web for information.",
)

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
