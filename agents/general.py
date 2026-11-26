

from typing import TypedDict, Annotated, Any

from langgraph.graph import StateGraph, START, add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage, AIMessage
)

from langchain_openai import ChatOpenAI

from tools.websearch import web_search


# 1. Define graph state
class GeneralState(TypedDict):
    query:str
    messages: Annotated[list[AnyMessage], add_messages]


class GeneralAgent:

    def __init__(self, model="openai/gpt-oss-120b"):

        # 2. Initialize LLM
        self.llm = ChatOpenAI(
            model=model,
            temperature=0.0,
            max_retries=2
        )

        # 3. Register tools
        self.tools = [web_search]
        self.llm_with_tools = self.llm.bind_tools(self.tools, tool_choice='auto')

        # 4. System prompt
        self.sys_msg = """
        You are an agent which handles general queries of the user.
        You have access to the following tools:
        1. web_search():
            Args:
            user_query: str
        
            Returns:
            Results after searching on the web.

        


        """

        # 5. Build graph
        self.graph = self._build_graph()


    # -------------------------
    # LLM NODE
    # -------------------------

    async def _llm_node(self, state: GeneralState):

        system_message = SystemMessage(
            content=f"""
            {self.sys_msg}
            User query: {state['query']}
            Prioritize IIT Bombay context when applicable. If the query is specifically asking for external academic/conference details (such as conference venues, dates, or visa rules for an IIT Bombay student), search the web directly for those official details without restricting the search.
            Only refuse with 'Please ask questions related to IIT Bombay only.' if the query is completely unrelated to IIT Bombay academics, campus life, or student travel.
            """
        )

        response = await self.llm_with_tools.ainvoke(
            [
                system_message,
                *state["messages"]
            ]
        )
        print(str(response))
        

        return {"messages": [response]}


    # -------------------------
    # BUILD GRAPH
    # -------------------------

    def _build_graph(self):

        builder = StateGraph(GeneralState)

        builder.add_node("llm", self._llm_node)

        builder.add_node(
            "tools",
            ToolNode(self.tools)
        )

        builder.add_edge(START, "llm")

        builder.add_conditional_edges(
            "llm",
            tools_condition
        )

        builder.add_edge("tools", "llm")

        return builder.compile()


    # -------------------------
    # PUBLIC INTERFACE
    # -------------------------

    async def ainvoke(self, query: str,chat_history : Annotated[list, add_messages]):
        messages = []
        if chat_history:
            messages.extend(chat_history)
        
    
        messages.append(HumanMessage(content=query))
                 

        result = await self.graph.ainvoke(
            {
                "messages": messages,
                "query":query
            },
            config={"recursion_limit": 10}
        )

        return result["messages"][-1].content
