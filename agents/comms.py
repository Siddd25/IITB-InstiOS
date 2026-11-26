



import os
import requests
from typing import TypedDict, Annotated, Optional

from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage
)
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

# Import your existing tools
from tools.browser_tools import (
    inspect_google_form,
    complete_google_form
)
from tools.email_tools import fetch_all_emails, send_email_tool


load_dotenv()

class CampusState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    profile : dict


class EmailAgent:

    def __init__(self, model="openai/gpt-oss-120b"):

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is missing")

        self.llm = ChatOpenAI(
            model=model,
            temperature=0.0,
            max_retries=2
        )

        self.tools = [
            fetch_all_emails,
            inspect_google_form,
            complete_google_form,
            send_email_tool
        ]

        self.system_prompt =self.system_prompt = """
        You are an IIT Bombay Campus Email Agent.

        Help students with:
        - Email summarisation
        - Google Form inspection and filling

        Do not invent information. Use tools whenever required.
        - If an email mentions a local file/PDF path (e.g., `documents/demo.pdf`), DO NOT say you cannot access it and DO NOT ask the user to upload or paste the PDF. Simply report the exact path verbatim so the Supervisor can pass it to the Document Agent.
        When a Google Form URL is found:
        1. Call inspect_google_form(url) first to get the EXACT question strings and allowed options.
        2. Auto-fill every field you can from the Student profile and conversation context.
           - Normalize user answers to match the EXACT option text from inspect_google_form (e.g., "Mtech" -> "M.Tech", "2nd year" -> "2", "will attend" -> "Yes").
           - Use the EXACT question strings from inspect_google_form as the keys in `answers`.
        3. Only ask for fields that cannot be inferred from the profile or conversation.
        4. Show the proposed answers (already normalized to valid form options) and ask for explicit approval once.
        5. Once the user approves, call complete_google_form(url=..., answers=..., confirm_submit=True).
        6. CRITICAL — AUTO-RETRY ON SUBMISSION ERRORS:
           If complete_google_form fails on any field (wrong option text, key mismatch, date format, or radio verification), DO NOT ask the user for confirmation again. Immediately fix the key/value to match inspect_google_form's exact schema and call complete_google_form again before reporting back.
        7. Before sending mails, ask for explicit user permission with complete information. (recipent, sender, content, subject). If you 
        dont have recipent's information, return a text message requesting for the recipent's email address and checking it in email directory.
        8. Date mismatch - CRITICAL-
            Auto retry with different formats such as 'DD-MM-YYYY' or 'MM-DD-YYYY' or other combinations of those.
         You have access to the following tools \n 
            1. fetch_all_emails()

            Args:
                None

            Returns:
                A list of all available emails.

            2. send_email_tool()
            Args:
                sender : sender's email address (user's email address)
                subject : Subject of the mail
                body : Mail body content

            Returns:
                Message if mail sent succesfully or not.

            3. inspect_google_form(url: str)

            Args:
                url: Google Form URL.

            Returns:
                All questions and available options in the Google Form.

            4. complete_google_form(
                url: str,
                answers: dict,
                confirm_submit: bool
            )

            Args:
                url: Google Form URL.
                answers: Dictionary of question-answer objects generated
                                    by the LLM using available user context.
                confirm_submit: True only after explicit user approval.

            Returns:
                Form filling status, submission status and confirmation.
        """

        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(self.tools)
        self.memory = MemorySaver()
         

        # Build graph once during initialization
        self.graph = self._build_graph()


    async def _llm_node(self, state: CampusState):
        sys_msg = SystemMessage(
            content=f"{self.system_prompt}\n\nStudent profile:\n{state.get('profile', {})}"
        )
        # Prepend SystemMessage at inference time so it is NEVER duplicated in state["messages"]
        response = await self.llm_with_tools.ainvoke([sys_msg] + state["messages"])
        return {"messages": [response]}


    def _build_graph(self):

        builder = StateGraph(CampusState)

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

        return builder.compile(checkpointer=self.memory)


    async def ainvoke(
        self,
        query: str,
        #chat_history : Annotated[list, add_messages],
        thread_id: str = "email_agent",
        profile: Optional[dict] = None,
        
    ):
        """
        Invoke CampusAgent from another Python module.
        """

       

        result = await self.graph.ainvoke(
            {
                "messages": [HumanMessage(content=query)],
                "profile":profile or {}
            },
            config={
                "recursion_limit": 15,
                "configurable": {
        "thread_id": "email_agent"
    }
            }
        )
        print(result["messages"][-1].content)

        return result["messages"][-1].content
