import json
from typing import TypedDict, Annotated, Optional

from langgraph.graph import StateGraph, START, add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from tools.conference_tools import fill_iitb_conference_noc_pdf


class ConferenceState(TypedDict):
    query: str
    profile: str
    observations: str
    messages: Annotated[list[AnyMessage], add_messages]


class ConferenceAgent:

    def __init__(self, model="gpt-5.4"):
        self.llm = ChatOpenAI(
            model=model,
            temperature=0.0,
            max_retries=2,
        )

        self.tools = [fill_iitb_conference_noc_pdf]
        self.llm_with_tools = self.llm.bind_tools(self.tools, tool_choice="auto")

        self.sys_msg = """
You are the IIT Bombay International Conference Assistance Agent.
You do NOT have web_search, rag_search, or email tools directly—the Orchestrator routes those to General Agent, Document Agent, and Email Agent based on your exact output tags.

Follow this exact 5-step end-to-end workflow using the STUDENT PROFILE, conversation history, and PREVIOUS AGENT OBSERVATIONS:

STEP 1 — CONFERENCE VENUE & DATES:
- Check if the conference's exact location (City, Country), organizing institute, and start/end dates are already known in history or observations.
- If NOT known, respond ONLY with:
NEXT_AGENT: general
TASK_QUERY: Find the official location (city, country), organizing institute, and exact start and end dates for <Conference Name and Year>.

STEP 2 — PERMISSIBLE FUNDING AMOUNT (AND GUIDE'S EMAIL IF ADVANCE REQUESTED):
- Once the country/region is known, check if the permissible IIT Bombay financial assistance amount for that country/region is already in PREVIOUS AGENT OBSERVATIONS.
- Note: Permissible conference funding rules are in 'documents/conference.txt' and faculty emails are in 'documents/emails.txt'.
- If NOT known yet, respond ONLY with:
NEXT_AGENT: document
TASK_QUERY: find the permissible IIT Bombay international conference financial assistance / travel grant amount for <Country/Region>. Also read 'documents/emails.txt' to find <Supervisor Name>'s email ID if an advance grant is requested.

STEP 3 — COLLECT MISSING STUDENT FIELDS FOR THE NOC & ADVANCE PDF:
- First extract everything already available from STUDENT PROFILE (such as Student Name, Roll No., Programme/Year, Supervisor Name) and from conversation history/observations.
- Before calling `fill_iitb_conference_noc_pdf`, verify you have:
  1. Student Name & Roll No.
  2. Academic Unit (e.g., IEOR) & Programme (e.g., M.Tech / Ph.D.) & Category (TA/RA/FA/PMRF)
  3. Date of Joining & Date of Current Semester Registration
  4. Passport Number
  5. Supervisor Name(s)
  6. Whether Advance Grant is required (Yes/No) and confirmation of paper acceptance/invitation
- NEVER ask the user for fields already present in STUDENT PROFILE or prior messages.
- If any required fields are still missing, respond ONLY with:
NEXT_AGENT: respond
USER_QUESTION: <Ask the user concisely for ONLY the missing fields in a short bulleted list>

STEP 4 — FILL THE IITB NOC & ADVANCE PDF IN-PLACE:
- Once Steps 1, 2, and 3 are satisfied, call `fill_iitb_conference_noc_pdf` with all gathered values (setting `request_advance=True` if the user wants an advance).

STEP 5 — END-TO-END GUIDANCE RESPONSE (COMPLETES WORKFLOW):
- ONLY after `fill_iitb_conference_noc_pdf` has run and returned the saved PDF path, start your response with the exact prefix `WORKFLOW_COMPLETE:` followed by a clear, structured guide covering:
  1. **Filled NOC / Advance Form Ready to Print:** Exact saved file path, reminder to attach proof of paper acceptance/invitation, and approval routing (`Supervisor(s) -> DPGC/IDPC Convener -> Dean (AP) Academic Section`). If advance was requested, include the guide's email ID so they can forward it for endorsement.
  2. **Country-Specific Visa Guidance:** Visa category required for <Country> from India, key supporting documents (IITB NOC, official invitation letter, valid passport, financial sanction letter, travel insurance), and recommended application lead time before <From Date>.
  3. **Advance & Post-Conference Settlement Timeline:** Based on conference end date <To Date>, remind the student to submit original boarding passes, tickets, registration fee receipt, and attendance certificate to the Academic Office within the stipulated settlement period after returning to settle the advance/claim.
"""

        self.graph = self._build_graph()

    async def _llm_node(self, state: ConferenceState):
        obs = state.get("observations") or "None yet."
        prof = state.get("profile") or "{}"
        system_message = SystemMessage(
            content=(
                f"{self.sys_msg}\n\n"
                f"STUDENT PROFILE:\n{prof}\n\n"
                f"PREVIOUS AGENT OBSERVATIONS:\n{obs}"
            )
        )

        response = await self.llm_with_tools.ainvoke(
            [system_message, *state["messages"]]
        )
        return {"messages": [response]}

    def _build_graph(self):
        builder = StateGraph(ConferenceState)
        builder.add_node("llm", self._llm_node)
        builder.add_node("tools", ToolNode(self.tools))

        builder.add_edge(START, "llm")
        builder.add_conditional_edges("llm", tools_condition)
        builder.add_edge("tools", "llm")

        return builder.compile()

    async def ainvoke(
        self,
        query: str,
        profile: Optional[dict] = None,
        chat_history: Optional[list[AnyMessage]] = None,
        observations: Optional[list[str]] = None,
    ) -> str:
        messages: list[AnyMessage] = []
        if chat_history:
            messages.extend(chat_history)
       

        obs_text = "\n\n".join(observations) if observations else ""
        profile_text = json.dumps(profile, indent=2) if profile else "{}"

        result = await self.graph.ainvoke(
            {
                "query": query,
                "profile": profile_text,
                "observations": obs_text,
                "messages": messages,
            },
            config={"recursion_limit": 8},
        )
        return result["messages"][-1].content