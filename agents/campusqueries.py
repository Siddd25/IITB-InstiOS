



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

from tools.instiapp_tools import get_mess_data, get_placement_data, add_campus_event, get_upcoming_campus_events


# 1. Define graph state
class InstiState(TypedDict):
    query:str
    messages: Annotated[list[AnyMessage], add_messages]


class InstiAgent:

    def __init__(self, model="openai/gpt-oss-120b"):

        # 2. Initialize LLM
        self.llm = ChatOpenAI(
            model=model,
            temperature=0.0,
            max_retries=2
        )

        # 3. Register tools
        self.tools = [get_mess_data, get_placement_data,add_campus_event,get_upcoming_campus_events]
        self.llm_with_tools = self.llm.bind_tools(self.tools, tool_choice='auto')

        # 4. System prompt
        self.sys_msg = """
        You are an agent who has best knowledge of the IITB Insititute.
        You can answer questions about placements and mess menu.
        You are also responsible for managing student calendar which has important events listed for the student.
        You have access to the following tools:
        1. get_placement_data():
        Args: 
            None
        Returns: json format placement blog data.

        2. get_mess_data():
        Args:
            None
        Returns: json format mess menu for each hostel.    

        3. add_campus_event()
        Args:
            title: str ,
            start_time: str in 'YYYY-MM-DD HH:MM' (ISO)format,
            location: str,
            category: str,
            notes: str,
        Returns:
            A string message if event is added succesfully.  

        4. get_upcoming_campus_events():
        Args: 
            from_date: str in 'YYYY-MM-DD HH:MM' (ISO) format
        Returns:
            A list of events if events found in student calander else 'No upcoming campus events found' message.



        """

        # 5. Build graph
        self.graph = self._build_graph()


    # -------------------------
    # LLM NODE
    # -------------------------

    async def _llm_node(self, state: InstiState):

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

        builder = StateGraph(InstiState)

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
