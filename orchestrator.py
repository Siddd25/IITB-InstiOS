


import asyncio
import operator
from typing import TypedDict, Annotated, Literal
import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langgraph.checkpoint.memory import MemorySaver

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage
)

from langgraph.graph import StateGraph, START, END, add_messages
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from agents.comms import EmailAgent
from agents.doc import DocumentAgent
from agents.general import GeneralAgent

from agents.campusqueries import InstiAgent
from agents.physical_rag_agent import PRAgent
from agents.conference_assistance import ConferenceAgent
import os

load_dotenv(Path(__file__).with_name(".env"))
config = {"configurable": {"thread_id": "orchestrator"}}
memory = MemorySaver()
##Agent must be able to order food and track orders after ordering on H2 / Aromas 

# ---------------------------------------
# 1. SUPERVISOR DECISION
# ---------------------------------------

class RoutingDecision(BaseModel):

    next_action: Literal["email", "document", "general","insti","p_rag","respond","conference"] = Field(
        description="The next action the supervisor should take"
    )

    task_query: str = Field(
        description="Specific query to pass to the selected agent"
    )

    document_path: str = Field(
        default="",
        description="Actual local document path if Document Agent is selected"
    )

    reasoning: str = Field(
        description="Reason for selecting this action"
    )


# ---------------------------------------
# 2. GRAPH STATE
# ---------------------------------------

def reset_or_add(existing: list[str], new: list[str]) -> list[str]:
    if new == ["__RESET__"]:
        return []
    return existing + new

class OrchestratorState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    observations: Annotated[list[str], reset_or_add]
    completed_agents: Annotated[list[str], reset_or_add]
    next_action: str
    task_query: str
    document_path: str
    conference_active: bool 
    is_new_turn: bool

MODEL = 'gpt-5.4'
# ---------------------------------------
# 3. ORCHESTRATOR
# ---------------------------------------

PROFILE_ENV_KEYS = {
    "user_name":            "USER_NAME",
    "user_email":           "USER_EMAIL",
    "user_roll_no":         "USER_ROLL_NO",
    "user_hostel":          "USER_HOSTEL",
    "user_hostel_room":     "USER_HOSTEL_ROOM",
    "user_guide":           "USER_GUIDE",
    "user_course_and_year": "USER_COURSE_AND_YEAR",
}


def load_student_profile() -> dict[str, str]:
    """Build the student profile injected into the Email / Conference / final prompts."""
    profile = {
        key: (os.getenv(env_name) or "").strip()
        for key, env_name in PROFILE_ENV_KEYS.items()
    }

    missing = [PROFILE_ENV_KEYS[k] for k, v in profile.items() if not v]
    if missing:
        raise RuntimeError(
            "Missing student profile value(s) in .env: " + ", ".join(missing)
        )

    return profile
class CampusOrchestrator:

    def __init__(self):

        self.campus_agent = EmailAgent(model='gpt-5.4')
        self.doc_agent = DocumentAgent(model = 'gpt-5.4')
        self.general_agent = GeneralAgent(model = 'gpt-5.4')
        self.insti_agent = InstiAgent(model= MODEL)
        self.p_rag_agent = PRAgent(model=MODEL)
        self.conference_agent = ConferenceAgent(model=MODEL)

        self.profile = self.profile = load_student_profile()

       

        self.llm = ChatOpenAI(
            model="gpt-5.4",
            temperature=0.0,
            max_retries=2
        )

        self.router = self.llm.with_structured_output(
            RoutingDecision,
            method="json_mode"
        )

        self.sys_msg = """
        You are the central Supervisor Agent of IIT Bombay Campus AI.

        You MUST REFUSE to answer any Question which is not relevant to IIT Bombay.

        You coordinate specialist agents.

        For Email directory, there is a txt available at 'documents/emails.txt'.   

        For Conference Assistance, there is a txt available at 'documents/conference.txt'

        If encounter a task which requires to draft a email, take user's permission and draft a email to correct recipent after checking the email directory.  

        AVAILABLE AGENTS:

        1. Email Agent:
        Searches student emails, notices, circulars, announcements, and links. It is also responsible for drafting and sending emails to the correct recipent.
        Also inspects and submits Google Forms on behalf of the student once required fields and user confirmation are obtained.
        If you need the exact email address, get it from the email directory.

        2. Document Agent:
        Reads and extracts information from uploaded or local PDF and TXT files when a document path is provided. Also searches the indexed campus knowledge base (running courses, slots, instructors, 
        eligibility restrictions, academic rules, and archived email dumps) using hybrid RAG retrieval. Route here whenever a file is uploaded or when the user asks specific questions about running courses, course restrictions, academic policies,
        or indexed documents.
            
        3. Insti Agent:
        Agent which has access to Users instiapp account. It can answer questions on placements, internships, mess menu for hostels.
        It also manages the student calander and stores and retreives events from the student calander.

        4. Physical RAG agent.
        Has access to cctv of campus restraurants. Can answer questions related to rush in restraurants and cafes inside IIT Bombay like 'Gulmohar', 'cafe Quantum', 'Cafe 92' , 'Cafe 97', 


        5. General Agent:
        Performs web searches and answers open-ended informational queries about professors, departments, campus facilities, or topics not found in the Document Agent's knowledge base or Email Agent. 

        6. Conference Agent: Handles end-to-end international conference travel assistance, visa NOC form filling, advance grant requests, and post-conference settlement guidance.
                
           ROUTING RULES:
        0. CONFERENCE AGENT (FIRST RESORT FOR INTERNATIONAL CONFERENCES):
- Route immediately to "conference" whenever the user mentions presenting at, attending, or applying for a visa NOC, funding, or advance grant for an international conference/symposium/meeting.

        1. DOCUMENT AGENT (FIRST RESORT FOR FILES & CAMPUS KNOWLEDGE):
        - Always route here first when a document path (pdf or txt) is provided.
        - Also route here FIRST for queries about courses (codes, instructors, slots, venues, prerequisites, eligibility restrictions), academic policies, or indexed campus documents.
        - If Document Agent returns "Answer not found.", immediately route to EMAIL AGENT to check if any information is available in the emails.

        2. EMAILS AGENT:
        - Use for personal student webmail queries, recent inbox circulars, announcements, deadlines, drafting/sending emails, or filling Google Forms.

        3. INSTI AGENT:
        - Use for information about campus placements, internships, mess menus.
        - Also handles the student calander of campus events. Any query regarding calendar or events should be delegated to INSTI Agent.

        4. Physical RAG agent:
        - Any query involving physical information (Rush is a cafe/ restraurant) should be routed to this agent.

        5. GENERAL AGENT (WEB SEARCH & FALLBACK)    
        - Use for general informational queries about professors, departments, campus facilities, or topics requiring a live web search. You last resort to get answer for a query when other Agents dont have satisfactory results.

        6. EMAIL TO DOCUMENT WORKFLOW:
                If the Email Agent finds an email containing
                a relevant document path:

        - Examine the Email Agent's result.
        - Identify the actual local path of the document.
        - Decide whether the Document Agent is needed.
        - If needed, select the Document Agent and
                    pass the actual document path.

        7. EMAIL DRAFTING & SENDING WORKFLOW:
            1. DRAFTING (NO PERMISSION NEEDED): When the user asks to write, draft, or send an email, route immediately to "email" (or "document" first to read 'documents/emails.txt' for the recipient's address). Do NOT ask the user for permission just to draft an email.
            2. APPROVAL GATE: Once the Email Agent returns a complete draft (Recipient, Subject, Body), route to "respond" so the user can review and approve it.
            3. SENDING (PERMISSION REQUIRED): Only after the user explicitly approves the draft in the chat history, route to "email".

        8. YOU CONTROL ALL DELEGATION:
                Every specialist agent returns its result to you.
                You must evaluate the result before deciding
                what happens next.

                Never assume that one agent directly invokes
                another agent.

        9. DO NOT REPEAT WORK:
                Check completed_agents before invoking an agent.
                Do not invoke an agent again unless additional
                information genuinely requires another search.

        10. FINAL RESPONSE:
                Select "respond" when you have sufficient
                information to answer the user's query.


        11. Never invent information or document paths.

                OUTPUT FORMAT (JSON):
                You must respond ONLY with a valid JSON object matching this exact schema:
                {
                    "next_action": "email" | "document" | "respond" | "general" | "p_rag" | "insti" | "conference",
                    "task_query": "specific query for the selected agent, or empty string if next_action is respond",
                    "document_path": "local PDF file path if next_action is document, otherwise empty string",
                    "reasoning": "brief explanation of why you chose this next_action"
                }
        """

        self.graph = self._build_graph()



    async def _supervisor_node(self, state: OrchestratorState):
        if state.get("conference_active"):
            print("\n[Supervisor] Conference workflow active -> routing directly to conference")
            return {
                "next_action": "conference",
                "task_query": state["messages"][-1].content,
                "is_new_turn": False,
            }

        # Case 2: Decide whether to clear old state or keep current turn's findings
        if state.get("is_new_turn"):
            observations_list = []
            completed_list = []
            state_updates = {
                "observations": ["__RESET__"],
                "completed_agents": ["__RESET__"],
                "is_new_turn": False,
            }
        else:
            observations_list = state.get("observations", [])
            completed_list = state.get("completed_agents", [])
            state_updates = {}

        # Case 3: Run your existing supervisor router prompt
        observations_text = "\n\n".join(observations_list)
        existing_doc_path = state.get("document_path")

        observations = "\n\n".join(state.get("observations", []))
        completed = state.get("completed_agents", [])
        existing_doc_path = state.get("document_path")

        context = f"""
    RESULTS FROM PREVIOUS AGENTS:
    {observations if observations else "No agents have been called yet."}

    CURRENT DOCUMENT PATH IN STATE: {existing_doc_path if existing_doc_path else "None"}
    COMPLETED AGENTS: {completed}

    Decide the next action using the RoutingDecision tool:
    1. DOCUMENT AGENT (FILES OR KNOWLEDGE BASE RAG):
    - If a local/uploaded document path exists in state ({existing_doc_path}) or was found by a previous agent, set next_action="document" and document_path to that path.
    - If the user asks about running courses, slots, instructors, course restrictions, academic policies, or indexed campus knowledge (even when document_path is None), set next_action="document", leave document_path=None, and set task_query to the user's question so Document Agent can search the Chroma knowledge base.
    2. FALLBACK TO GENERAL AGENT (WEB SEARCH):
    - If "document" is already in {completed} and returned "Answer not found." or could not answer the query, try searching the information in the mails. If nothing works, delegate task to General Agent.
    - Also You can call this agent when web_search is needed.
    3. Any query regarding any physical information like rush at a Cafe (Gulmohar, Cafe 92, Cafe 97) will be delegated to the Physical RAG Agent.
    4. Everything related to Emails (checking, summarizing, drafting, sending etc) will be handled by the Email Agent.
    5. Route to Insti Agent if query is about campus placements, internships or mess menus, events or calanders.
    6. USER INPUT / APPROVAL NEEDED: Specialist agents cannot talk directly to the user. If an agent needs missing personal details or explicit approval before submitting a Google Form, set next_action="respond".
    7. FORMS: Anything related to forms (getting the Form link to submitting it) will be handled by the Email Agent.
    8. NEVER write the final user answer yourself; only call the RoutingDecision tool.
    
    """

        decision = await self.router.ainvoke(
            [
                SystemMessage(content=self.sys_msg),
                *state["messages"],
                HumanMessage(content=context),
            ]
        )

        print(f"\n[Supervisor] Decision: {decision.next_action}")
        print(f"[Supervisor] Reason: {decision.reasoning}")

        state_updates.update({
            "messages": [AIMessage(content=decision.reasoning)],
            "next_action": decision.next_action,
            "task_query": decision.task_query,
            "document_path": decision.document_path or existing_doc_path,
        })
        return state_updates

        # return {
        #     "messages": [AIMessage(content=decision.reasoning)],
        #     "next_action": decision.next_action,
        #     "task_query": decision.task_query,
        #     # Preserve existing uploaded doc_path if router didn't specify a new one
        #     "document_path": decision.document_path or existing_doc_path,
        # }

    # ---------------------------------------
    # 5. EMAIL AGENT NODE
    # ---------------------------------------

    async def _email_node(self, state: OrchestratorState):

        print("\n[Orchestrator] Calling Email Agent...")

        result = await self.campus_agent.ainvoke(
            query=state["task_query"],
            profile=self.profile,
            
        )

        return {
            "observations": [
                f"EMAIL AGENT RESULT:\n{result}"
            ],
            "completed_agents": ["email"]
        }


    # ---------------------------------------
    # 6. DOCUMENT AGENT NODE
    # ---------------------------------------

    async def _document_node(self, state: OrchestratorState):

        print("\n[Orchestrator] Calling Document Agent...")

        path = state.get("document_path")  # May be None for Chroma RAG queries

        result = await self.doc_agent.ainvoke(
            query=state["task_query"],
            doc_path=path,
            chat_history=state["messages"]
            
        )

        return {
            "observations": [
                f"DOCUMENT AGENT RESULT:\n{result}"
            ],
            "completed_agents": ["document"]
        }

    async def _conference_node(self, state: OrchestratorState):
        print("\n[Orchestrator] Calling Conference Agent...")

        result = await self.conference_agent.ainvoke(
            query=state.get("task_query") or state["messages"][-1].content,
            chat_history=state["messages"],
            observations=state.get("observations", []),
            profile=self.profile,
        )

        # Case A: Conference workflow is completely done -> release lock & send final response
        if "WORKFLOW_COMPLETE:" in result:
            clean_answer = result.split("WORKFLOW_COMPLETE:", 1)[1].strip()
            return {
                "observations": [f"CONFERENCE AGENT RESULT:\n{clean_answer}"],
                "completed_agents": ["conference"],
                "conference_active": False,
                "next_action": "respond",
            }

        # Case B: Conference Agent needs user input -> keep conference_active=True for next turn, go to final
        if "NEXT_AGENT: respond" in result:
            question = result.split("USER_QUESTION:", 1)[-1].strip() if "USER_QUESTION:" in result else result
            return {
                "observations": [f"CONFERENCE AGENT RESULT:\n{question}"],
                "conference_active": True,
                "next_action": "respond",
            }

        # Case C: Conference Agent delegates a sub-task to general / document / email
        for target in ("general", "document", "email"):
            if f"NEXT_AGENT: {target}" in result:
                sub_query = result.split("TASK_QUERY:", 1)[-1].strip() if "TASK_QUERY:" in result else state["task_query"]
                doc_path = "documents/conference.txt" if target == "document" and "conference.txt" in sub_query else state.get("document_path", "")
                return {
                    "observations": [f"CONFERENCE AGENT DELEGATION -> {target}:\n{sub_query}"],
                    "conference_active": True,
                    "next_action": target,
                    "task_query": sub_query,
                    "document_path": doc_path,
                }

        # Fallback if ConferenceAgent returned a direct answer without tags
        return {
            "observations": [f"CONFERENCE AGENT RESULT:\n{result}"],
            "completed_agents": ["conference"],
            "conference_active": False,
            "next_action": "respond",
        }

    async def _general_node(self, state: OrchestratorState):
    
            print("\n[Orchestrator] Calling General Agent...")
    
            result = await self.general_agent.ainvoke(
                query=state["task_query"],
                chat_history=state["messages"]
                
                
            )
    
            return {
                "observations": [
                    f"GENERAL AGENT RESULT:\n{result}"
                ],
                "completed_agents": ["general"]
            }
    async def _insti_node(self, state: OrchestratorState):
        
        print("\n[Orchestrator] Calling INSTI Agent...")

        result = await self.insti_agent.ainvoke(
            query=state["task_query"],
            chat_history=state["messages"]
            
            
        )

        return {
            "observations": [
                f"INSTI AGENT RESULT:\n{result}"
            ],
            "completed_agents": ["insti"]
        }

    async def _prag_node(self, state: OrchestratorState):
            
            print("\n[Orchestrator] Calling P-RAG Agent...")
    
            result = await self.p_rag_agent.ainvoke(
                query=state["task_query"],
                chat_history=state["messages"]
                
                
            )
    
            return {
                "observations": [
                    f"PRAG AGENT RESULT:\n{result}"
                ],
                "completed_agents": ["P_RAG"]
            }


    # ---------------------------------------
    # 7. FINAL RESPONSE NODE
    # ---------------------------------------

    async def _final_node(self, state: OrchestratorState):

        observations = "\n\n".join(
            state.get("observations", [])
        )

        response = await self.llm.ainvoke(
            [
                SystemMessage(content=f"""
                You are the final response generator for IIT Bombay Campus AI. Answer as if you own the answer and not like you have searched it.
                For any answer do not explicitly mention'IIT BOMBAY', it is implicit.
                YOU MUST REFUSE TO ANSWER ANY QUERY WHICH IS NOT RELAVANT TO IIT BOMBAY.
                Student Profile: {self.profile}

                Answer the user's original question using the specialist agent results when available.
                Never ask the user for information already present in their Student Profile.
                When presenting proposed Google Form entries for approval, list the exact option values (e.g., "2", not "2nd year") and end by asking: "Reply 'yes' to submit."
                """),
                *state["messages"],
                HumanMessage(content=f"""
                Results collected from specialist agents:

                {observations}

                Prepare the final answer.
                """)
            ]
        )

        return {
            "messages": [response]
            
        }


    # ---------------------------------------
    # 8. CONDITIONAL ROUTING
    # ---------------------------------------

    def _route(self, state: OrchestratorState):

        action = state["next_action"]
        if action =='general':
            return "general"

        if action == "email":
            return "email"

        if action == "document":
            return "document"

        
        if action == "insti":
            return "insti"

        if action == "p_rag":
            return "p_rag"
        
        if action == "conference":
            return "conference"
        

        return "final"


    # ---------------------------------------
    # 9. BUILD GRAPH
    # ---------------------------------------
    def _after_worker_route(self, state: OrchestratorState):
        if state.get("conference_active"):
            return "conference"
        return "supervisor"
    def _build_graph(self):

        builder = StateGraph(OrchestratorState)

        builder.add_node("supervisor", self._supervisor_node)
        builder.add_node("general", self._general_node)
        builder.add_node("email", self._email_node)
        builder.add_node("insti", self._insti_node)
        builder.add_node("document", self._document_node)
        builder.add_node("final", self._final_node)
        builder.add_node("p_rag", self._prag_node)
        builder.add_node("conference", self._conference_node)

        builder.add_edge(START, "supervisor")

        builder.add_conditional_edges(
            "supervisor",
            self._route,
            {
                "email": "email",
                "document": "document",
                "insti": "insti",
                "general": "general",
                "p_rag": "p_rag",
                "conference": "conference",
                "final": "final",
            },
        )

        builder.add_conditional_edges(
            "conference",
            self._route,
            {
                "general": "general",
                "document": "document",
                "email": "email",
                "final": "final",
            },
        )


        for worker in ("email", "document", "general"):
            builder.add_conditional_edges(
                worker,
                self._after_worker_route,
                {
                    "conference": "conference",
                    "supervisor": "supervisor",
                },
            )

        builder.add_edge("insti", "supervisor")
        builder.add_edge("p_rag", "supervisor")

        # IMPORTANT:
        # Both agents return control to the supervisor.

        # builder.add_edge("email", "supervisor")
        # builder.add_edge("document", "supervisor")
        # builder.add_edge("general", "supervisor")
        # builder.add_edge("insti",'supervisor')
        # builder.add_edge("p_rag","supervisor")
        # builder.add_edge("conference","supervisor")

        builder.add_edge("final", END)

        return builder.compile(checkpointer=memory)


    # ---------------------------------------
    # 10. PROCESS QUERY
    # ---------------------------------------

    async def process(self, user_query: str):


       

        result = await self.graph.ainvoke(
            {
                "messages": [HumanMessage(content=user_query)],
                # "observations": ["__RESET__"],
                # "completed_agents": ["__RESET__"],
                "next_action": "",
                "task_query": user_query,
                "document_path": "",
                "is_new_turn": True,
                
            },
            config={"recursion_limit": 15, "configurable": {"thread_id": "orchestrator"}}
        )

        final_answer = result["messages"][-1].content

        

        return final_answer


    # ---------------------------------------
    # 11. CHAT LOOP
    # ---------------------------------------

    async def chat(self):

        print("\n===== IITB CAMPUS AI =====")
        print("Type 'exit' to quit.\n")

        while True:

            user_query = input("\nYou: ").strip()

            if user_query.lower() in ["exit", "quit", "q"]:
                print("Campus AI: Goodbye!")
                break

            if not user_query:
                continue

            try:
                result = await self.process(user_query)
                print("\nCampus AI:", result)

            except Exception as e:
                print(f"\nError: {e}")


async def main():

    orchestrator = CampusOrchestrator()
    await orchestrator.chat()


if __name__ == "__main__":
    asyncio.run(main())
