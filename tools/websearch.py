from typing import Optional, Union
from langchain_tavily import TavilySearch
from langchain_core.tools import tool

tavily_tool = TavilySearch(
    max_results=5,
    topic="general",
    include_answer=True,
    search_depth="advanced",
)


@tool
def web_search(
    query: Optional[str] = None,
    id: Optional[Union[str, int]] = None,
    cursor: Optional[int] = None,
) -> str:
    """Performs a web search using a text query and returns summarized search results."""
    if not query and id is not None:
        return (
            "Opening individual search results by ID or URL is not supported. "
            "Synthesize your answer directly from the search snippets already returned, "
            "or run web_search with a new text `query`."
        )
    if not query:
        return "Please provide a text `query` string to search."

    raw = tavily_tool.invoke({"query": query})

    if isinstance(raw, dict):
        parts = []
        if raw.get("answer"):
            parts.append(f"Summary: {raw['answer']}")
        for item in raw.get("results", []):
            title = item.get("title", "Untitled")
            content = item.get("content", "")
            url = item.get("url", "")
            parts.append(f"- {title} ({url}): {content}")
        return "\n\n".join(parts) if parts else "No results found."

    return str(raw)