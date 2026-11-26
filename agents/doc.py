

# from typing import TypedDict, Annotated, Any

# from langgraph.graph import StateGraph, START, add_messages
# from langgraph.prebuilt import ToolNode, tools_condition

# from langchain_core.messages import (
#     AnyMessage,
#     HumanMessage,
#     SystemMessage, AIMessage
# )

# from langchain_groq import ChatGroq

# from tools.doc_tools import read_pdf
# from tools.doc_tools import read_txt


# # 1. Define graph state
# class DocumentState(TypedDict):
#     doc_path: str
#     messages: Annotated[list[AnyMessage], add_messages]


# class DocumentAgent:

#     def __init__(self, model="openai/gpt-oss-120b"):

#         # 2. Initialize LLM
#         self.llm = ChatGroq(
#             model=model,
#             temperature=0.0,
#             max_retries=2
#         )

#         # 3. Register tools
#         self.tools = [read_pdf,read_txt]
#         self.llm_with_tools = self.llm.bind_tools(self.tools, tool_choice='auto')

#         # 4. System prompt
#         self.sys_msg = """
#         You are a Document Intelligence Agent.

#         Your job is to answer user query by reading a document of type pdf or txt.

#         Instructions:

#         1. Use the exact document path provided.
#         2. Read the extracted doc text carefully.
#         3. Answer only using information found in the document.
#         4. If the answer is not present, return exactly:
#            Answer not found.
#         5. Never invent information.

#         You have acces to the following tools:
#         1. read_pdf():
#             Args: 
#                 path : str 
#             Returns:
#                 All text read from a PDF document
#         2. read_txt():
#             Args:   
#                 path: str
#             Returns:
#                 All text read from a txt document
            


#         """

#         # 5. Build graph
#         self.graph = self._build_graph()


#     # -------------------------
#     # LLM NODE
#     # -------------------------

#     async def _llm_node(self, state: DocumentState):

#         system_message = SystemMessage(
#             content=f"""
#             {self.sys_msg}

#              document path: {state['doc_path']}
#              Use the correct tool depending on the document type with this exact path
# #            and answer the question using its contents.
#             """
#         )

#         response = await self.llm_with_tools.ainvoke(
#             [
#                 system_message,
#                 *state["messages"]
#             ]
#         )
#         print(str(response))
        

#         return {"messages": [response]}


#     # -------------------------
#     # BUILD GRAPH
#     # -------------------------

#     def _build_graph(self):

#         builder = StateGraph(DocumentState)

#         builder.add_node("llm", self._llm_node)

#         builder.add_node(
#             "tools",
#             ToolNode(self.tools)
#         )

#         builder.add_edge(START, "llm")

#         builder.add_conditional_edges(
#             "llm",
#             tools_condition
#         )

#         builder.add_edge("tools", "llm")

#         return builder.compile()


#     # -------------------------
#     # PUBLIC INTERFACE
#     # -------------------------

#     async def ainvoke(self, query: str,chat_history : Annotated[list, add_messages], doc_path: str):
#         messages = []
#         if chat_history:
#             messages.extend(chat_history)
        
    
#         messages.append(HumanMessage(content=query))
                 

#         result = await self.graph.ainvoke(
#             {
#                 "doc_path": doc_path,
#                 "messages": messages
#             },
#             config={"recursion_limit": 10}
#         )

#         return result["messages"][-1].content




from typing import TypedDict, Annotated, Optional

from langgraph.graph import StateGraph, START, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from tools.doc_tools import read_pdf, read_txt
from tools.rag_tools import search_knowledge_base
from langchain_openai import ChatOpenAI

class DocumentState(TypedDict):
    doc_path: Optional[str]
    messages: Annotated[list[AnyMessage], add_messages]


class DocumentAgent:

    def __init__(self, model="openai/gpt-oss-120b"):
        self.llm = ChatOpenAI(
            model=model,
            temperature=0.0,
            max_retries=2,
        )

        # Register both direct file readers and the RAG retrieval tool
        self.tools = [read_pdf, read_txt, search_knowledge_base]
        self.llm_with_tools = self.llm.bind_tools(self.tools, tool_choice="auto")

        self.sys_msg = """
        You are a Document & Campus Knowledge Intelligence Agent.

        

        You have access to three tools:
        1. read_pdf(path: str) -> Reads all text from a specific PDF file path.
        2. read_txt(path: str) -> Reads all text from a specific TXT file path.
        3. search_knowledge_base(query: str, source_filter: Optional[str]) -> Searches indexed IITB course catalogs, ASC rules, circulars.

        Routing Rules:
        - If a valid `doc_path` is provided (not None/empty), call `read_pdf` (for .pdf) or `read_txt` (for .txt) using that exact path.
        - If `doc_path` is empty/None, AND the user asks about running courses, slots, instructors, eligibility restrictions, campus policies, or archived emails, call `search_knowledge_base(query=...)`.
        - If a retrieved chunk mentions another slot code, rule, or prerequisite not shown in the snippet, call `search_knowledge_base` again with that specific term before answering.
        - Answer strictly using retrieved/read content. If the answer is not present, return:
        Answer not found.
        - Never invent information.

        When query is regarding 'course syllabus' you can query the rag tool with 'course description' for whichever course it is.
"""

        self.graph = self._build_graph()

    async def _llm_node(self, state: DocumentState):
        doc_path = state.get("doc_path")
        path_instruction = (
            f"Provided document path: {doc_path}"
            if doc_path
            else "Provided document path: None (use search_knowledge_base for campus courses, rules, or emails)."
        )

        system_message = SystemMessage(
            content=f"{self.sys_msg}\n\n{path_instruction}"
        )

        response = await self.llm_with_tools.ainvoke(
            [system_message, *state["messages"]]
        )
        return {"messages": [response]}

    def _build_graph(self):
        builder = StateGraph(DocumentState)
        builder.add_node("llm", self._llm_node)
        builder.add_node("tools", ToolNode(self.tools))

        builder.add_edge(START, "llm")
        builder.add_conditional_edges("llm", tools_condition)
        builder.add_edge("tools", "llm")

        return builder.compile()

    async def ainvoke(
        self,
        query: str,
        chat_history: Optional[list[AnyMessage]] = None,
        doc_path: Optional[str] = None,
    ) -> str:
        messages: list[AnyMessage] = []
        if chat_history:
            messages.extend(chat_history)

        messages.append(HumanMessage(content=query))

        result = await self.graph.ainvoke(
            {
                "doc_path": doc_path,
                "messages": messages,
            },
            config={"recursion_limit": 10},
        )

        return result["messages"][-1].content