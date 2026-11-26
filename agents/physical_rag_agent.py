



from typing import TypedDict, Annotated, Any

from langgraph.graph import StateGraph, START, add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage, AIMessage
)

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from tools.vision_tools import check_crowd


# 1. Define graph state
class PRState(TypedDict):
    query:str
    messages: Annotated[list[AnyMessage], add_messages]


class PRAgent:  

    def __init__(self, model="openai/gpt-oss-120b"):

        # 2. Initialize LLM
        self.llm = ChatOpenAI(
            model=model,
            temperature=0.0,
            max_retries=2
        )

        # 3. Register tools
        self.tools = [check_crowd]
        self.llm_with_tools = self.llm.bind_tools(self.tools, tool_choice='auto')

        # 4. System prompt
        self.sys_msg = """
        You are an agent who has access to all restraurant cctvs across the campus
        You can answer questions whether a restraurant is crowded or not, for the user to plan his visit.
        if there are more than 10 people, there's a slight possibility of the place being crowded.
        You have access to the following tools:
        1. check_crowd():
        Args: 
            None
        Returns: Number of people in the Restraurant/Cafe.

               


        """

        # 5. Build graph
        self.graph = self._build_graph()


    # -------------------------
    # LLM NODE
    # -------------------------

    async def _llm_node(self, state: PRState):

        system_message = SystemMessage(
            content=f"""
            {self.sys_msg}" \n User query: {state['query']}
            
            """
        )

        response = await self.llm_with_tools.ainvoke(
            [
                system_message,
                *state["messages"]
            ]
        )
        print(response)
        

        return {"messages": [response]}


    # -------------------------
    # BUILD GRAPH
    # -------------------------

    def _build_graph(self):

        builder = StateGraph(PRState)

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
        print("insti agent invoked")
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
