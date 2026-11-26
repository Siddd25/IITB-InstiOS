# # import uuid
# # import chainlit as cl
# # from langchain_core.messages import HumanMessage
# # from orchestrator import CampusOrchestrator

# # # Initialize once at module level so it is shared safely across sessions
# # orchestrator = CampusOrchestrator()


# # @cl.set_starters
# # async def set_starters():
# #     return [
# #         cl.Starter(
# #             label="Check recent webmails",
# #             message="Summarize my recent emails and highlight any urgent deadlines or Google Forms.",
# #             icon="/public/mail.svg",
# #         ),
# #         cl.Starter(
# #             label="Find professor details",
# #             message="Who is Prof. Saurabh Jain at IIT Bombay and what are his research areas?",
# #             icon="/public/search.svg",
# #         ),
# #         cl.Starter(
# #             label="Draft an R&D inquiry email",
# #             message="Draft an email to Prof. Saurabh Jain asking about R&D project opportunities.",
# #             icon="/public/write.svg",
# #         ),
# #         cl.Starter(
# #             label="Check Endsem Timetable",
# #             message="Check my emails for the Endsem timetable PDF and tell me the exam dates.",
# #             icon="/public/calendar.svg",
# #         ),
# #     ]


# # @cl.on_chat_start
# # async def on_chat_start():
# #     # Set a unique thread_id per user session; do NOT send a welcome message here
# #     # so the @cl.set_starters buttons remain visible on the landing screen.
# #     cl.user_session.set("thread_id", str(uuid.uuid4()))


# # @cl.on_message
# # async def on_message(message: cl.Message):
# #     thread_id = cl.user_session.get("thread_id")
# #     if not thread_id:
# #         thread_id = str(uuid.uuid4())
# #         cl.user_session.set("thread_id", thread_id)

# #     inputs = {
# #         "messages": [HumanMessage(content=message.content)],
# #         "observations": ["__RESET__"],
# #         "completed_agents": ["__RESET__"],
# #         "next_action": "",
# #         "task_query": message.content,
# #         "document_path": "",
# #     }
# #     config = {
# #         "recursion_limit": 15,
# #         "configurable": {"thread_id": thread_id},
# #     }

# #     final_answer = ""

# #     try:
# #         # Stream node-by-node updates as LangGraph executes
# #         async for event in orchestrator.graph.astream(
# #             inputs, config=config, stream_mode="updates"
# #         ):
# #             for node_name, output in event.items():

# #                 if node_name == "supervisor":
# #                     action = output.get("next_action")
# #                     query = output.get("task_query")
# #                     doc_path = output.get("document_path")

# #                     async with cl.Step(name=f"Supervisor → {action}", type="llm") as step:
# #                         details = f"**Next Action:** `{action}`"
# #                         if query:
# #                             details += f"\n**Task Query:** {query}"
# #                         if doc_path:
# #                             details += f"\n**Document Path:** `{doc_path}`"
# #                         step.output = details

# #                 elif node_name == "email":
# #                     obs = output.get("observations", [""])[-1]
# #                     async with cl.Step(name="Email Agent", type="tool") as step:
# #                         step.output = obs

# #                 elif node_name == "document":
# #                     obs = output.get("observations", [""])[-1]
# #                     async with cl.Step(name="Document Agent", type="tool") as step:
# #                         step.output = obs

# #                 elif node_name == "general":
# #                     obs = output.get("observations", [""])[-1]
# #                     async with cl.Step(name="General Agent", type="tool") as step:
# #                         step.output = obs

# #                 elif node_name == "final":
# #                     final_answer = output["messages"][-1].content

# #         await cl.Message(content=final_answer).send()

# #     except Exception as e:
# #         await cl.Message(content=f"**Error:** {str(e)}").send()



# import uuid
# import chainlit as cl
# from langchain_core.messages import HumanMessage
# from orchestrator import CampusOrchestrator
# from instiapp_auth import login_instiapp_via_browser

# # Initialize once at module level so it is shared safely across sessions
# orchestrator = CampusOrchestrator()


# @cl.set_starters
# async def set_starters():
#     return [
#         cl.Starter(
#             label="🔐 Connect InstiApp",
#             message="Connect my InstiApp account",
#         ),
#         cl.Starter(
#             label="Check recent webmails",
#             message="Summarize my recent emails and highlight any urgent deadlines or Google Forms.",
#             icon="/public/mail.svg",
#         ),
#         cl.Starter(
#             label="Find professor details",
#             message="Who is Prof. Saurabh Jain at IIT Bombay and what are his research areas?",
#             icon="/public/search.svg",
#         ),
#         cl.Starter(
#             label="Draft an R&D inquiry email",
#             message="Draft an email to Prof. Saurabh Jain asking about R&D project opportunities.",
#             icon="/public/write.svg",
#         ),
#         cl.Starter(
#             label="Check Endsem Timetable",
#             message="Check my emails for the Endsem timetable PDF and tell me the exam dates.",
#             icon="/public/calendar.svg",
#         ),
#     ]


# @cl.on_chat_start
# async def on_chat_start():
#     # Set a unique thread_id per user session; do NOT send a welcome message here
#     # so the @cl.set_starters buttons remain visible on the landing screen.
#     cl.user_session.set("thread_id", str(uuid.uuid4()))


# # @cl.action_callback("instiapp_login")
# # async def on_instiapp_login(action: cl.Action):
# #     msg = cl.Message(content="Opening browser for IITB SSO login... Complete 2FA in the popup window.")
# #     await msg.send()

# #     try:
# #         await login_instiapp_via_browser()
# #         msg.content = "✅ Connected to InstiApp! You can now re-send your request."
# #         await msg.update()
# #     except Exception as e:
# #         msg.content = f"❌ Login failed or timed out: {e}"
# #         await msg.update()


# @cl.on_message
# async def on_message(message: cl.Message):
#     if message.content.strip().lower() == "connect my instiapp account":
#         msg = cl.Message(content="Opening browser for IITB SSO login... Complete 2FA in the popup window.")
#         await msg.send()
#         try:
#             await login_instiapp_via_browser()
#             msg.content = "✅ Connected to InstiApp! You can now ask for mess menus, events, etc."
#             await msg.update()
#         except Exception as e:
#             msg.content = f"❌ Login failed or timed out: {e}"
#             await msg.update()
#         return

#     thread_id = cl.user_session.get("thread_id")
#     if not thread_id:
#         thread_id = str(uuid.uuid4())
#         cl.user_session.set("thread_id", thread_id)

#     inputs = {
#         "messages": [HumanMessage(content=message.content)],
#         "observations": ["__RESET__"],
#         "completed_agents": ["__RESET__"],
#         "next_action": "",
#         "task_query": message.content,
#         "document_path": "",
#     }
#     config = {
#         "recursion_limit": 15,
#         "configurable": {"thread_id": thread_id},
#     }

#     final_answer = ""
#     needs_instiapp_auth = False

#     try:
#         # Stream node-by-node updates as LangGraph executes
#         async for event in orchestrator.graph.astream(
#             inputs, config=config, stream_mode="updates"
#         ):
#             for node_name, output in event.items():

#                 if node_name == "supervisor":
#                     action = output.get("next_action")
#                     query = output.get("task_query")
#                     doc_path = output.get("document_path")

#                     async with cl.Step(name=f"Supervisor → {action}", type="llm") as step:
#                         details = f"**Next Action:** `{action}`"
#                         if query:
#                             details += f"\n**Task Query:** {query}"
#                         if doc_path:
#                             details += f"\n**Document Path:** `{doc_path}`"
#                         step.output = details

#                 elif node_name in ("email", "document", "general"):
#                     obs = output.get("observations", [""])[-1]
#                     if "AUTH_REQUIRED" in obs:
#                         needs_instiapp_auth = True

#                     step_names = {
#                         "email": "Email Agent",
#                         "document": "Document Agent",
#                         "general": "General Agent",
#                     }
#                     async with cl.Step(name=step_names[node_name], type="tool") as step:
#                         step.output = obs

#                 elif node_name == "final":
#                     final_answer = output["messages"][-1].content

#         if "AUTH_REQUIRED" in final_answer:
#             needs_instiapp_auth = True

#         actions = (
#             [
#                 cl.Action(
#                     name="instiapp_login",
#                     label="🔐 Connect InstiApp (IITB SSO)",
#                     payload={"action": "login"},
#                 )
#             ]
#             if needs_instiapp_auth
#             else []
#         )

#         await cl.Message(content=final_answer, actions=actions).send()

#     except Exception as e:
#         await cl.Message(content=f"**Error:** {str(e)}").send()



import uuid
import chainlit as cl
from langchain_core.messages import HumanMessage
from orchestrator import CampusOrchestrator
from instiapp_auth import login_instiapp_via_browser

# Initialize once at module level so it is shared safely across sessions
orchestrator = CampusOrchestrator()

AGENT_STEP_NAMES = {
    "email": "📧 Email Agent",
    "document": "📄 Document Agent",
    "insti": "🏫 Insti Agent",
    "general": "🌐 General Agent",
}


@cl.set_starters
async def set_starters():
    return [
        cl.Starter(
            label="🔐 Connect InstiApp",
            message="Connect my InstiApp account",
        ),
        cl.Starter(
            label="💼 Latest Placement Blog",
            message="Summarize the latest IIT Bombay placement blog updates.",
            
        ),
        cl.Starter(
            label="🍽️ Today's Mess Menu",
            message="What is today's mess menu for my hostel?",
            
        ),
        cl.Starter(
            label="📧 Unread Notices & Forms",
            message="Summarize my recent emails and highlight any urgent deadlines or Google Forms.",
          
        ),
        cl.Starter(
            label="📚 Course & Timetable Check",
            message="Check my emails for the Endsem timetable PDF and tell me the exam dates.",
            
        ),
    ]


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("thread_id", str(uuid.uuid4()))


# ── Action Callbacks ──────────────────────────────────────────────────────────

@cl.action_callback("instiapp_login")
async def on_instiapp_login(action: cl.Action):
    msg = cl.Message(content="Opening browser for IITB SSO login... Complete 2FA in the popup window.")
    await msg.send()
    try:
        await login_instiapp_via_browser()
        msg.content = "✅ Connected to InstiApp! You can now re-send your request."
        await msg.update()
    except Exception as e:
        msg.content = f"❌ Login failed or timed out: {e}"
        await msg.update()


@cl.action_callback("add_to_calendar")
async def on_add_to_calendar(action: cl.Action):
    # Re-injects a targeted prompt into the orchestrator to schedule the extracted event
    await on_message(
        cl.Message(content="Add the placement test/deadline from the last message to my Google Calendar with reminders.")
    )


@cl.action_callback("confirm_email_or_form")
async def on_confirm_email_or_form(action: cl.Action):
    await on_message(
        cl.Message(content="Confirmed. Please proceed with sending the email / submitting the Google Form.")
    )


# ── Main Message Handler ──────────────────────────────────────────────────────

@cl.on_message
async def on_message(message: cl.Message):
    if message.content.strip().lower() == "connect my instiapp account":
        msg = cl.Message(content="Opening browser for IITB SSO login... Complete 2FA in the popup window.")
        await msg.send()
        try:
            await login_instiapp_via_browser()
            msg.content = "✅ Connected to InstiApp! You can now ask for mess menus, placements, or events."
            await msg.update()
        except Exception as e:
            msg.content = f"❌ Login failed or timed out: {e}"
            await msg.update()
        return

    thread_id = cl.user_session.get("thread_id") or str(uuid.uuid4())
    cl.user_session.set("thread_id", thread_id)

    # Handle uploaded PDF/TXT files and open them in the Right-Pane Artifact Viewer
    doc_path = ""
    side_elements = []
    if message.elements:
        for el in message.elements:
            if el.path:
                doc_path = el.path
                if el.name.lower().endswith(".pdf"):
                    side_elements.append(cl.Pdf(name=el.name, path=el.path, display="side"))
                elif el.name.lower().endswith(".txt"):
                    side_elements.append(cl.Text(name=el.name, path=el.path, display="side"))
                break

    inputs = {
        "messages": [HumanMessage(content=message.content)],
        "observations": ["__RESET__"],
        "completed_agents": ["__RESET__"],
        "next_action": "",
        "task_query": message.content,
        "document_path": doc_path,
    }
    config = {
        "recursion_limit": 15,
        "configurable": {"thread_id": thread_id},
    }

    final_answer = ""
    needs_instiapp_auth = False
    used_agents = set()

    try:
        async for event in orchestrator.graph.astream(
            inputs, config=config, stream_mode="updates"
        ):
            for node_name, output in event.items():

                if node_name == "supervisor":
                    action = output.get("next_action")
                    query = output.get("task_query")
                    d_path = output.get("document_path")

                    async with cl.Step(name=f"⚡ Supervisor → {action}", type="llm") as step:
                        details = f"**Next Action:** `{action}`"
                        if query:
                            details += f"\n**Task Query:** {query}"
                        if d_path:
                            details += f"\n**Document Path:** `{d_path}`"
                        step.output = details

                elif node_name in AGENT_STEP_NAMES:
                    used_agents.add(node_name)
                    obs = output.get("observations", [""])[-1]
                    if "AUTH_REQUIRED" in obs:
                        needs_instiapp_auth = True

                    async with cl.Step(name=AGENT_STEP_NAMES[node_name], type="tool") as step:
                        step.output = obs

                elif node_name == "final":
                    final_answer = output["messages"][-1].content

        if "AUTH_REQUIRED" in final_answer:
            needs_instiapp_auth = True

        # Build contextual action buttons based on which agent ran & content
        actions = []
        if needs_instiapp_auth:
            actions.append(
                cl.Action(
                    name="instiapp_login",
                    label="🔐 Connect InstiApp (IITB SSO)",
                    payload={"action": "login"},
                )
            )

        lower_ans = final_answer.lower()
        if "insti" in used_agents and any(k in lower_ans for k in ["test", "gd", "interview", "deadline", "venue"]):
            actions.append(
                cl.Action(
                    name="add_to_calendar",
                    label="📅 Add to Google Calendar",
                    payload={"action": "calendar"},
                )
            )

        if "email" in used_agents and any(k in lower_ans for k in ["draft", "confirm", "submit", "google form"]):
            actions.append(
                cl.Action(
                    name="confirm_email_or_form",
                    label="✅ Confirm & Send / Submit",
                    payload={"action": "confirm"},
                )
            )

        await cl.Message(
            content=final_answer or "⚠️ No response generated by the `final` node.",
            actions=actions,
            elements=side_elements,
        ).send()

    except Exception as e:
        await cl.Message(content=f"**Error:** {str(e)}").send()