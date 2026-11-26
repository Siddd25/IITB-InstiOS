# InstiOS — IIT Bombay Campus AI Assistant

A multi-agent, tool-using campus assistant for IIT Bombay students. A single Chainlit chat
front-end talks to a LangGraph **supervisor / worker** graph that routes each request to one of
six specialist agents: Email, Document (file reading + hybrid RAG), Insti (InstiApp placements,
mess menus, campus calendar), Physical-RAG (CCTV crowd counting), General (web search) and
Conference (international-conference NOC/advance-grant workflow).

Everything runs locally on the student's machine. The only remote services are the LLM API
(OpenAI-compatible), Tavily (web search), InstiApp/gymkhana endpoints, Google Forms (via a real
browser) and the HuggingFace model hub (first-run download).

---

## 1. Repository map

| Path | Role |
| --- | --- |
| `app.py` | Chainlit UI entry point. Session/thread management, per-node "Step" trace, file uploads into the side-pane artifact viewer, contextual action buttons. |
| `orchestrator.py` | Supervisor graph: routing decision model, graph topology, final-answer node, CLI chat loop. |
| `agents/comms.py` | **Email Agent** — ReAct loop over webmail + Google-Form tools. |
| `agents/doc.py` | **Document Agent** — PDF/TXT reading + campus-knowledge-base RAG. |
| `agents/general.py` | **General Agent** — web search. |
| `agents/campusqueries.py` | **Insti Agent** — InstiApp placements/mess + local campus calendar. |
| `agents/physical_rag_agent.py` | **PRAgent (Physical RAG)** — café crowd counting from video. |
| `agents/conference_assistance.py` | **Conference Agent** — 5-step conference/visa/funding workflow. |
| `tools/email_tools.py` | Mock webmail REST client (list + send). |
| `tools/browser_tools.py` | Playwright Google-Forms inspector and multi-section autofiller/submitter. |
| `tools/doc_tools.py` | `read_pdf` (PyMuPDF) and `read_txt`. |
| `tools/rag_tools.py` | Hybrid BM25 + dense retrieval, RRF fusion, cross-encoder reranking, source expansion. |
| `tools/vision_tools.py` | YOLOv8n person tracking over `gulmohar.mp4`, unique-ID crowd count. |
| `tools/instiapp_tools.py` | InstiApp placement-blog / mess APIs + SQLite calendar. |
| `tools/conference_tools.py` | Coordinate-based filler for the IITB NOC/advance-grant PDF. |
| `tools/websearch.py` | Tavily search wrapper. |
| `webservices.py` | FastAPI "Mock IITB Webmail API" — the inbox the Email Agent reads/writes. |
| `instiapp_auth.py` | Headful Playwright IITB-SSO login that persists InstiApp cookies. |
| `temp.ipynb` | Offline knowledge-base build: HTML→Markdown/plain-text extraction, table-aware chunking, Chroma indexing experiments. |
| `documents/` | Knowledge-base corpus (course catalogues, conference funding rules, faculty email directory) + NOC template PDF. |
| `storage/chroma_db/` | Persisted Chroma vector store (`collection_name="iitb_campus_kb"`, ~415 embeddings). |
| `campus_calendar.db` | SQLite store for student calendar events. |
| `generated_forms/` | Output folder for filled NOC/advance PDFs. |
| `google_profile/` | Persistent Chromium profile used for Google Form submissions. |
| `public/logo.png` | Chainlit UI logo. |
| `yolov8n.pt`, `gulmohar.mp4`, `tt.pdf` | Vision model + café video, and the sample Endsem timetable PDF. |
| `.chainlit/config.toml` | UI name (`InstiOS`), full chain-of-thought display, uploads enabled. |
| `requirements.txt` | Python dependency set (added for reproducibility). |

---

## 2. End-to-end logic (no code, logic only)

### 2.1 Request lifecycle

1. **Chainlit** receives the message. On chat start a UUID `thread_id` is stored in the user
   session; it is reused for every turn so the LangGraph checkpointer keeps conversation state.
2. `on_message` extracts **at most one attached file**; the path becomes `document_path`, and PDFs
   / TXT files are also rendered in the right-hand artifact pane.
3. A fresh input state is constructed: the human message, `observations=["__RESET__"]`,
   `completed_agents=["__RESET__"]`, `next_action=""`, `task_query=<message>`,
   `document_path=<path or "">`. `recursion_limit` is 15.
4. The graph is streamed with `stream_mode="updates"`, so the UI can draw one collapsible Step per
   node (supervisor decision, each agent's observation, then the final answer).
5. After the run, action buttons are attached conditionally (§2.5) and the final message is sent
   with the side-pane elements.

### 2.2 Graph topology

```
START → supervisor
supervisor --(next_action)--> email | document | insti | general | p_rag | conference | final
conference --(next_action)--> general | document | email | final
email | document | general --(after worker)--> conference (if conference_active) | supervisor
insti | p_rag ------------------------------------> supervisor
final → END
```

* The **conference** node is special: while `conference_active` is true, the supervisor is bypassed
  on the next turn and control goes straight back to the conference agent, so a multi-turn
  workflow is not hijacked by the router.
* All ordinary workers return to the supervisor, which decides whether more work is needed or the
  answer is ready (`next_action="respond"` → the `final` node).
* `MemorySaver` checkpointing keyed by `thread_id` gives per-conversation persistence.

### 2.3 State schema

| Key | Reducer / semantics |
| --- | --- |
| `messages` | `add_messages` — append-only conversation, accumulated AI reasoning notes included. |
| `observations` | Custom `reset_or_add`: sending `["__RESET__"]` clears the list; otherwise appended. Holds `"<AGENT> RESULT:\n…"` strings. |
| `completed_agents` | Same reducer; used to stop the supervisor repeating work. |
| `next_action`, `task_query`, `document_path` | Router output forwarded to the selected node; `document_path` falls back to the previously known path. |
| `conference_active` | Workflow lock for the conference pipeline. |
| `is_new_turn` | When true, observations/completed_agents are wiped before routing (prevents turn-N results leaking into turn N+1). |

### 2.4 Supervisor decision logic

* The supervisor calls an LLM with **structured output** (`RoutingDecision`) in JSON mode:
  `next_action` ∈ {`email`,`document`,`general`,`insti`,`p_rag`,`respond`,`conference`},
  `task_query`, `document_path`, `reasoning`.
* It is fed (a) a long static system prompt with the agent catalogue, routing rules and workflow
  policies, (b) the full message history, and (c) a dynamically built context block summarising
  prior observations, the current document path and the completed-agent set.
* The **reasoning string is appended to the conversation as an AI message**, so later turns can see
  why routing happened.
* Domain guardrails in the prompt: refuse non-IITB questions; never invent document paths; draft
  email without asking permission but **require explicit approval before sending**; forms are the
  Email Agent's job; defer to the Document Agent first for files and campus knowledge and fall back
  to Email then Web.
* Conference lock short-circuit: if `conference_active`, return `next_action="conference"`
  immediately, with the last human message as the task.

### 2.5 Final-answer node and UI affordances

* The `final` node is a plain LLM call that receives the student profile and **all** observations,
  then writes the answer in the assistant's own voice (no "I searched …" phrasing), never asking
  for profile data it already has, and printing exact form option values with the instruction
  `Reply 'yes' to submit`.
* Buttons are added after generation:
  * **Connect InstiApp (IITB SSO)** — if any agent output or the final answer contains
    `AUTH_REQUIRED`.
  * **Add to Google Calendar** — if the Insti agent ran and the answer mentions test/GD/interview/
    deadline/venue.
  * **Confirm & Send / Submit** — if the Email agent ran and the answer mentions draft/confirm/
    submit/Google Form.
* Each button re-injects a canned prompt into `on_message`, i.e. the button is another turn of the
  same graph, not a separate code path.

### 2.6 Worker agents

Every specialist is its own small LangGraph **ReAct loop**: one `llm` node bound to tools, a
`ToolNode`, `tools_condition` for branching, and recursion limit 8–10. Workers cannot talk to the
user; they return a text result to the supervisor.

| Agent | Model/tools | Behavioural logic |
| --- | --- | --- |
| Email | OpenAI chat model + `fetch_all_emails`, `inspect_google_form`, `complete_google_form`, `send_email_tool`; `MemorySaver` with a **fixed** thread id `email_agent` | Summarise/scan mail; when a form URL appears: inspect → normalise answers to the form's exact option strings → show proposal → submit only on approval; **auto-retry on submission errors without re-asking** (option text, key mismatch, date format); report local file paths verbatim instead of claiming it cannot read them. |
| Document | `read_pdf`, `read_txt`, `search_knowledge_base` | If a path is supplied, read that exact file; otherwise search the knowledge base for courses/slots/instructors/restrictions/policies/emails. May re-query for slot codes or prerequisites found in a chunk. Returns exactly `Answer not found.` when the corpus lacks the answer. |
| General | `web_search` (Tavily) | Answers open-ended/professor/department/live-web questions; biases towards IITB context but may search external conference/visa facts; refuses only for clearly unrelated queries. |
| Insti | `get_placement_data`, `get_mess_data`, `add_campus_event`, `get_upcoming_campus_events` | Uses the saved InstiApp cookie session for placements/mess JSON; reads/writes the local SQLite calendar for events (ISO `YYYY-MM-DD HH:MM`). |
| PRAgent | `check_crowd` | Counts unique people in the café video and answers "crowded / not crowded" style questions; prompt suggests >10 people implies likely crowding. |
| Conference | `fill_iitb_conference_noc_pdf` | Enforced 5-step pipeline: (1) venue/country/dates — delegate to `general` if unknown; (2) permissible funding slab + guide email — delegate to `document`; (3) collect missing NOC fields, asking the user only for what the profile/history lacks; (4) fill the PDF; (5) emit `WORKFLOW_COMPLETE:` + visa/settlement guidance. |

### 2.7 Conference protocol (tag-based sub-routing)

The conference agent cannot call other agents; it emits tags that the orchestrator parses:

* `NEXT_AGENT: general|document|email` + `TASK_QUERY: …` → the orchestrator sets
  `next_action` to that agent, keeps `conference_active=True`, and (for `document`) may pin
  `documents/conference.txt`.
* `NEXT_AGENT: respond` + `USER_QUESTION: …` → `conference_active` stays true, question is returned
  to the user, and the next turn re-enters the conference agent.
* `WORKFLOW_COMPLETE: <text>` → lock released, `<text>` becomes the observation and the graph goes
  to `final`.
* Untagged output is treated as a direct answer and ends the workflow.

---

## 3. Tool-level logic

### 3.1 Mock webmail (`webservices.py`, `tools/email_tools.py`)

* FastAPI service with an **in-memory** list of 8 seeded emails (academic notices, hostel/mess,
  events, cycle-tagging circular with a Google Form, Endsem timetable pointing at `tt.pdf`, Golden
  Jubilee form). No persistence: restarting the service resets the inbox.
* `GET /api/mock/webmail`, `GET /api/mock/webmail/{id}`, `POST /api/mock/webmail`
  (auto-incremented id, `datetime.now()` timestamp), plus `GET /` health text and `/docs`.
* The agent posts `{sender, subject, body, category}`; there is **no recipient field in the wire
  format** — the recipient is embedded in the body text, and the sender is recorded as the sender.
* The API base URL is hard-coded to `http://127.0.0.1:8000/api/mock/webmail`.

### 3.2 Google Forms automation (`tools/browser_tools.py`)

* **Inspect**: launches headful Chromium, walks every `[role=listitem]`, keeps only containers that
  actually contain an input control, reads the title from the `.M7eMe` heading, and classifies the
  widget (radio / checkbox / listbox / text). Options come from `aria-label`, then inner text, then
  the parent element. Each page is screenshotted (`form_page_<n>.png`) and the "Next" button is
  followed until absent. Output is a JSON array of pages → questions → {type, options}.
* **Submit**: uses a **persistent** Chromium profile (`./google_profile`) so a signed-in Google
  session can be reused. Answer keys are matched to questions by normalised whitespace/lowercase
  **substring containment**, and a key must match exactly one question or the run is aborted as
  ambiguous. Each field type has its own fill-and-verify path: text (`fill` then compare
  `input_value`), radio/checkbox (exact accessible name, then check `is_checked`), dropdown
  (open, scan visible options, scroll the list up to 20×250 px, `Escape` if not found), native
  date/time/number/email inputs.
* Safety gates: refuses unless `confirm_submit=True`; aborts the whole submission if any question
  is unmatched/unsupported or any supplied answer key went unused; screenshots
  `form_before_submission.png`; requires exactly one Submit button; verifies Google's
  "Your response has been recorded" text with a 15 s timeout and reports
  `submission_unverified` rather than submitting twice.

### 3.3 Document reading and hybrid RAG (`tools/doc_tools.py`, `tools/rag_tools.py`)

* `read_pdf` extracts per-page text with `--- Page n ---` markers and rejects non-PDF/nonexistent
  paths; `read_txt` returns raw text (also used for the faculty email directory).
* At import time the RAG module loads the persisted Chroma collection with the
  `BAAI/bge-base-en-v1.5` bi-encoder, materialises **every** chunk into memory, and builds a
  BM25 index with a `\w+` lowercase tokenizer. Both retrievers return 12 candidates.
* Query path: BM25 top-12 + dense top-12 → **Reciprocal Rank Fusion** with `k=60` and equal 0.5
  weights per source → top 15 candidates → **cross-encoder rerank** with
  `BAAI/bge-reranker-v2-m3` → top 5 → de-duplicate by `metadata["source"]` → for each surviving
  source, fetch **all** chunks with that source from Chroma and concatenate them → return at most
  3 full sources. This "expand to the full source" step is what makes a single table row answerable
  as a whole course record.
* `add_documents_to_kb` appends chunks to Chroma and rebuilds the in-memory BM25 index, keeping the
  two retrieval views consistent within a process.

### 3.4 Knowledge-base construction (`temp.ipynb`, `documents/`)

* Raw ASC (Academic Systems) HTML pages were scraped/saved, then converted with BeautifulSoup +
  markdownify; frameset pages are handled by iterating `<frame>/<iframe>` sources and concatenating
  per-frame Markdown. A cleanup pass removes images, `javascript:` links, empty table rows,
  separator-only rows, empty frame sections, and collapses blank lines; content after a `Search:`
  marker is dropped.
* Chunking is **table-aware**: pipe-delimited tables are grouped per course (a new chunk starts at a
  row whose first cell is a number, nested restriction sub-rows stay attached, header row repeated
  in every chunk); non-numbered tables (grading statistics) stay whole; free text uses a recursive
  splitter with `chunk_size=800`, `chunk_overlap≈100–120`.
* Documents ingested: `ieor_courses.txt`, `cs_courses.txt`, `chemical_courses.txt`,
  `cmind_courses.txt` (running-course catalogues with instructor, venue, slot, division,
  registration limit and per-batch/program eligibility restrictions), `conference.txt` (BoG
  financial-assistance rules: Scheme G1/G2 and Group A/B/C country slabs), `emails.txt` (faculty
  directory), the per-course files in `course_new/` (course info + grade statistics), and the
  email directory. Source metadata is the file stem or a friendly label, which is what the
  full-source expansion keys on.

### 3.5 Conference PDF filling (`tools/conference_tools.py`)

* The blank `documents/visa_form.pdf` is the official IIT Bombay "NOC for Visa and Advance Grant"
  form. Page 1 and page 2 each have a **hand-calibrated coordinate table** (a grid PDF was used to
  derive them) mapping field names to (x, y) draw positions.
* Values are drawn as text in a blue-ish colour; long values wrap to at most three lines using a
  per-field character budget. Tick boxes are marked with `X`. The NOC box is always ticked; the
  advance box only when `request_advance=True`.
* Supervisors are also stamped into the signature blocks as `Prof. <name>`.
* Output: `generated_forms/IITB_Conference_NOC_<sanitised roll no>.pdf`, with a count of populated
  fields and the absolute path returned to the agent. Date formats are free text — the LLM supplies
  them, so consistency depends on the prompt, not on validation.

### 3.6 InstiApp and campus calendar (`tools/instiapp_tools.py`, `instiapp_auth.py`)

* Login: headful Chromium opens `https://www.insti.app/`, polls once a second for up to 120 s, waits
  until the URL has passed the SSO/authorize/login stage **and** landed on `insti.app/feed`, then
  saves the full cookie jar (must include `sessionid`) to `.instiapp_cookies.json`. The browser is
  intentionally visible so the student can complete IITB SSO + 2FA.
* Data tools replay those cookies against
  `https://gymkhana.iitb.ac.in/instiapp/api/placement-blog` and `.../api/mess` (15 s timeout,
  `raise_for_status`). Missing/expired cookies surface as HTTP errors, which is why the graph can
  signal `AUTH_REQUIRED`.
* Calendar: SQLite `campus_calendar.db`, table `events(id, title, start_time, location, category,
  notes)`, created on demand; inserts are parameterised. "Upcoming" queries compare the ISO string
  against a `YYYY-MM-DD` cutoff, so lexical ISO ordering is what makes the range filter work.

### 3.7 Crowd counting (`tools/vision_tools.py`)

* Loads `yolov8n.pt`, opens `gulmohar.mp4`, tracks class 0 (person) with `conf=0.4` and tracker
  persistence, accumulates the set of track IDs over the whole clip, and annotates each frame with
  the running unique count. Stops on `q` or end of video and returns the final integer; the
  agent prompt turns that into a crowded/not-crowded judgement.
* `temp.py` is the same experiment as a standalone script that returns the string
  `crowded`/`not crowded`.

### 3.8 Web search (`tools/websearch.py`)

One Tavily tool (5 results, advanced depth, include-answer). If the model calls it with only an
`id`/`cursor`, the tool explains that individual result fetches are unsupported and asks for a text
query instead; otherwise it flattens Tavily's answer + result title/URL/content into readable text.

---

## 4. Configuration

Create a `.env` in the project root (it is git-ignored; `.env` is **not** committed).

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | **Yes** | All agents and the supervisor use `ChatOpenAI`. The Email Agent raises a startup error when the key is absent (its message text mentions GROQ, which is a leftover). |
| `TAVILY_API_KEY` | Yes, for web search | Backing key for `langchain_tavily.TavilySearch`. |
| `GROQ_API_KEY` | No (legacy) | `langchain_groq` is still imported; earlier versions used `openai/gpt-oss-120b` on Groq. Not needed by the current OpenAI-based code paths. |

### 4.1 Student profile (`self.profile`)

The orchestrator builds one profile dictionary at construction time and injects it into the Email
Agent, the Conference Agent and the `final` answer node. Every field is a **required** environment
variable; a missing value fails fast at startup with `Missing student profile value(s) in .env: ...`
rather than silently sending an empty name or roll number into an NOC or an email.

| Variable | Key in `self.profile` | Type / format | Example |
| --- | --- | --- | --- |
| `USER_NAME` | `user_name` | Full name, free text | `Siddhesh Madkaikar` |
| `USER_EMAIL` | `user_email` | Institute email | `siddhesh.madkaikar@iitb.ac.in` |
| `USER_ROLL_NO` | `user_roll_no` | Roll number, no spaces | `25M1526` |
| `USER_HOSTEL` | `user_hostel` | Hostel name | `Hostel 19` |
| `USER_HOSTEL_ROOM` | `user_hostel_room` | Room number as text | `2099` |
| `USER_GUIDE` | `user_guide` | Supervisor, with title prefix | `Prof. Saurabh Jain` |
| `USER_COURSE_AND_YEAR` | `user_course_and_year` | Programme + year | `M.Tech 2nd year` |

Downstream usage, so the format of each value matters:

* `user_roll_no` is the NOC roll number written into
  `generated_forms/IITB_Conference_NOC_<roll>.pdf` and the filename, so it must be space-free.
* `user_guide` is used both as the conference NOC approving authority and as the addressee when the
  Email Agent drafts a guide-approval mail — keep the `Prof.` prefix.
* `user_hostel` + `user_hostel_room` are quoted verbatim as the applicant's address/contact in forms
  and email signatures.
* `user_course_and_year` distinguishes Group A/B/C when the conference funding slab is computed from
  `documents/conference.txt`, so keep the degree and year accurate.

Timing: values are read **once**, when the orchestrator object is created at module import of
`app.py`/`orchestrator.py`. Editing `.env` requires restarting Chainlit (or the CLI). `load_dotenv()`
is called explicitly with the path `<project root>/.env`, so the working directory Chainlit is
launched from does not matter.

> If you have not yet switched the hard-coded literal in `CampusOrchestrator.__init__` over to the
> environment loader, the keys above are what that loader expects; until then the literals in
> `orchestrator.py` still win.

Model configuration is hard-coded: the supervisor/final/general/insti/p_rag/conference paths use
`gpt-5.4` with `temperature=0.0`, `max_retries=2`; the worker defaults are `openai/gpt-oss-120b`
overridden to `gpt-5.4` by the orchestrator. Routing uses JSON-mode structured output.

Other local configuration:

* `.chainlit/config.toml` — assistant name `InstiOS`, `cot = "full"`, spontaneous uploads enabled
  (any file type, up to 20 files / 500 MB).
* Student profile (name, email, roll no., hostel/room, guide, programme) comes from the
  `USER_*` keys in `.env` — see §4.1. Point those keys at a different student instead of editing
  source code; the same seven values feed the Email, Conference and final-answer prompts.
* No secrets are read from `.instiapp_cookies.json` other than the InstiApp session cookies; that
  file and `google_profile/` contain authenticated browser state and must not be shared.

---

## 5. Setup and run

### 5.0 Prerequisites

* Windows/macOS/Linux with a **desktop session** (several tools launch a visible browser).
* Python **3.10–3.12** (3.12 is what the project was developed and verified on).
* ~5 GB free disk (PyTorch + two HuggingFace models + video).
* API keys for OpenAI (required) and Tavily (for web search).

### 5.1 Install

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
python -m playwright install chromium
```

If you need a specific PyTorch build (e.g. CUDA), install it **before** `requirements.txt`:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 5.2 Configure

Create `.env` in the **project root** (it is git-ignored). Copy this block and fill in your own
values — the two API keys are secrets, the seven `USER_*` values are the student profile:

```dotenv
# ---- Secrets (required) ----
OPENAI_API_KEY=sk-...            # supervisor + all agents (ChatOpenAI)
TAVILY_API_KEY=tvly-...          # web search tool

# ---- Legacy, optional: not used by the current OpenAI code paths ----
# GROQ_API_KEY=gsk_...

# ---- Student profile (all 7 required; see §4.1) ----
USER_NAME=Siddhesh Madkaikar
USER_EMAIL=siddhesh.madkaikar@iitb.ac.in
USER_ROLL_NO=25M1526
USER_HOSTEL=Hostel 19
USER_HOSTEL_ROOM=2099
USER_GUIDE=Prof. Saurabh Jain
USER_COURSE_AND_YEAR=M.Tech 2nd year
```

Validation and gotchas:

```bash
# every key must be present and non-empty; this prints nothing if the profile loads
python -c "from orchestrator import load_student_profile; print(load_student_profile())"
```

* Values may contain spaces (`Hostel 19`, `Prof. Saurabh Jain`) — no quoting needed. Do **not** put a
  `#` inside a value; `python-dotenv` treats the rest of the line as a comment.
* `USER_HOSTEL_ROOM` and `USER_ROLL_NO` are used inside filenames, so keep them alphanumeric.
* `load_dotenv()` points at `<project root>/.env` explicitly, so starting Chainlit from another
  directory is safe — but a **missing** `.env` makes the orchestrator raise at startup instead of
  running with a blank profile.
* Changing any key needs a Chainlit restart; nothing re-reads `.env` at request time.
* Never commit `.env`. Note that `.instiapp_cookies.json` and `google_profile/` are *not* ignored by
  `.gitignore`, so avoid `git add -A` in this repo.

### 5.3 Run — order matters

**Terminal 1 — mock webmail API (must be on port 8000):**

```bash
python -m uvicorn webservices:app --host 127.0.0.1 --port 8000
```

Verify: open `http://127.0.0.1:8000/` (should return the "Mock IITB Webmail API is running" JSON)
or `http://127.0.0.1:8000/docs`. Restarting this clears all sent mail.

**Terminal 2 — the chat UI (use a port other than 8000):**

```bash
chainlit run app.py -w --port 8003
```

Open `http://localhost:8003`. `-w` enables hot reload. Port 8003 is arbitrary — Chainlit's default
8000 would collide with the webmail API, which is the single most common "nothing works" cause.
If `chainlit` is not on PATH, use `python -m chainlit run app.py -w --port 8003`.

**Optional terminal-only mode** (no UI, same orchestrator; profile/state handled in-process):

```bash
python orchestrator.py
```

Type `exit`/`quit`/`q` to leave. This path does not touch Chainlit sessions and keeps one thread id
for the whole session.

### 5.4 First-run downloads / assets

* `BAAI/bge-base-en-v1.5` (~440 MB) and `BAAI/bge-reranker-v2-m3` (~2.3 GB) are fetched on the first
  RAG query. Pre-warm them to make later runs fast and offline-friendly:
  ```bash
  python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-base-en-v1.5'); CrossEncoder('BAAI/bge-reranker-v2-m3')"
  ```
* `yolov8n.pt` is committed in the repo root, so Ultralytics does not need to download it.
* `storage/chroma_db/` is committed with the index pre-built (~415 embeddings), so no ingestion step
  is required to reproduce the RAG behaviour.

### 5.5 Optional: InstiApp connection (placements / mess / events)

1. In the chat, press **🔐 Connect InstiApp** or type `Connect my InstiApp account`.
2. A Chromium window opens at `insti.app`; complete IITB SSO and 2FA there.
3. When `insti.app/feed` loads, the cookie jar is written to `.instiapp_cookies.json` and the chat
   confirms. Every later Insti query reuses it; delete the file (or re-run the flow) when it expires.

### 5.6 Optional: rebuild the knowledge base

The ingestion logic lives in `temp.ipynb` (HTML → Markdown/plain-text → table-aware chunks →
`Chroma.add_documents`). To rebuild: run the frame-extraction cell over the saved ASC HTML, run the
chunking cell over `documents/`, then re-create the collection. The runtime module expects
`storage/chroma_db` with collection `iitb_campus_kb`; chunk text and `metadata["source"]` are the
contract that the full-source expansion relies on.

### 5.7 Smoke test (5 minutes)

1. Webmail API returns JSON on `/api/mock/webmail`.
2. Chat answers a KB question, e.g. *"Who teaches IE 624 and in which slot?"* → IE 624,
   Manjesh Kumar Hanawal, slot 10, LC 002 (course info also in `documents/course_new/IE 624.txt`).
3. Ask for a recent-mail summary → the Email Agent reads the mock inbox.
4. Ask a web question (e.g. a professor's research areas) → General Agent; this exercises Tavily.
5. Ask *"Is Gulmohar crowded?"* → PRAgent runs YOLO over `gulmohar.mp4`; a window shows the counter.
6. Upload `tt.pdf` and ask for exam dates → Document Agent reads the PDF.
7. Only when you want to test live side effects: run a Google Form submission (creates/updates
   `google_profile/` and screenshots) and the NOC PDF fill (writes to `generated_forms/`).

---

## 6. Reproducibility notes

* **Deterministic-ish outputs**: all LLM calls use `temperature=0.0`; the routing step uses JSON
  structured output. Sampling is not the only variance source — model name/version, retrieval
  order for ties, and email timestamps (`datetime.now()`) also change output.
* **State**: `MemorySaver` is in-process only. Restarting Chainlit resets all graph memory; the only
  durable local state is `campus_calendar.db`, `.instiapp_cookies.json`, `google_profile/`,
  `generated_forms/` and the Chroma store.
* **Ports**: 8000 = webmail API (hard-coded in the tool), 8003 = Chainlit (chosen, not hard-coded).
* **Models**: change `MODEL`/model strings in `orchestrator.py` and the agent constructors to run a
  different provider; `ChatOpenAI` honours `OPENAI_BASE_URL` for OpenAI-compatible gateways.
* **Browser**: `playwright install chromium` is mandatory; the forms and SSO flows are headful by
  design (`headless=False`), so they will not work over a headless/CI-only shell.
* **No test suite** exists in the repository; verification is the manual smoke test in §5.7.
* The repo currently has **no commits** on `master`. `.gitignore` deliberately does **not** cover
  `.instiapp_cookies.json` or `google_profile/`, so both authenticated browser artefacts are
  untracked-but-ignorable: never commit them.

---

## 7. Known limitations and gotchas (report material)

1. **Hard-coded student profile** and a single hard-coded email address (`siddhesh.madkaikar@…`):
   the system assumes exactly one user.
2. **Email "sending" is a mock** — it appends to an in-memory FastAPI list. No SMTP, no recipient
   field, and no persistence across API restarts.
3. **Sync HTTP inside async graphs**: the email list tool uses `requests` in an async node, blocking
   the event loop during the call.
4. **Fixed thread ids**: the Email Agent's checkpointer uses the constant `"email_agent"`, so its
   memory is shared across chat sessions; the orchestrator uses the session thread id.
5. **Delegation is text-protocol based** (tag parsing for the conference workflow). Malformed tags
   silently fall through to "treat as final answer".
6. **Loop safety** relies on `recursion_limit` (15 outer, 8–10 inner), not on explicit cycle
   detection.
7. **Form automation is DOM-heuristic**: Google Forms class names (`M7eMe`) and role-based locators
   are brittle; submission requires exact option text and one-to-one key matching.
8. **PDF filling depends on calibrated coordinates**, so a different template version shifts every
   field. No OCR/annotation-field fallback.
9. **Vision tool assumes a GUI** (`cv2.imshow`/`waitKey`) and processes the whole video synchronously
   per call — slow, and it opens a window on the user's desktop.
10. **Privacy/security**: Playwright profiles, InstiApp session cookies and a real mailbox form
    submission are on disk; `.env` holds API keys. Keep `google_profile/`, `.instiapp_cookies.json`
    and `.env` out of version control and shared artifacts.
11. **Local corpus only**: answers about courses/funding are limited to what was scraped, so the
    "Answer not found." path is a real user-visible outcome that triggers the Email → Web fallback.
12. **Not containerised, not a service**: no Docker, no auth on the Chainlit app, single-process
    only; concurrent users would share the module-level orchestrator and its in-memory state.

---

## 8. Design decisions worth discussing in a report

* **Supervisor/worker over a single ReAct agent** — separate prompts, tools and recursion budgets
  keep each domain auditable and make "who did what" visible in the UI trace.
* **Two-level retrieval (hybrid + rerank + source expansion)** balances lexical precision on course
  codes with semantic recall on policy prose, and re-assembles whole records so table rows are
  never half-answered.
* **Table-aware chunking** was chosen because ASC catalogues are wide Markdown tables; naive
  splitters sever a course row from its restriction sub-table.
* **Explicit approval gates** (email send, form submit, `confirm_submit=False` default) encode a
  human-in-the-loop policy for irreversible actions, and the UI surfaces them as buttons.
* **Tag-based inter-agent messaging** keeps the conference workflow deterministic (a fixed 5-step
  state machine) while still reusing the general/document/email capabilities.
* **Persisted browser profiles** trade some hygiene for usability: real SSO and real form submission
  need a logged-in browser, so the profile is a first-class artifact of the system.
