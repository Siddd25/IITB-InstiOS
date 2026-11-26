from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel


app = FastAPI(
    title="Mock IITB Webmail API",
    description="Simulated Webmail service for testing campus assistant agents.",
    version="1.0.0",
)


# 1. Data Models

class Email(BaseModel):
    id: int
    sender: str
    subject: str
    body: str
    category: str
    timestamp: str


class EmailCreate(BaseModel):
    sender: str
    subject: str
    body: str
    recipient: Optional[str] = None
    category: Optional[str] = "General"


# 2. In-Memory Mock Email Database

MOCK_EMAILS_DB: List[Email] = [
    Email(
        id=1,
        sender="academic.office@iitb.ac.in",
        subject="URGENT: IE 605 Re-Exam Quiz Registration",
        body=(
            "All students enrolled in IE 605 must register for the "
            "re-exam quiz before tonight 11:59 PM via the student portal."
        ),
        category="Academic",
        timestamp="2026-10-19T09:30:00",
    ),
    Email(
        id=2,
        sender="hostel12.mess@iitb.ac.in",
        subject="Mess Maintenance & Rebate Deadline Notice",
        body=(
            "Hostel 12 mess will be closed on Oct 24th due to maintenance. "
            "Please file your mess rebates on InstaMess by Oct 22nd. "
            "Google Form for rebate - "
            "https://docs.google.com/forms/d/e/1FAIpQLScaWMBzVTbNJh2HIfqOjXNlNVR5gXRyzTsgvKNRTmMgax_bjw/viewform?usp=header"
        ),
        category="Hostel/Mess",
        timestamp="2026-10-19T10:15:00",
    ),
    Email(
        id=3,
        sender="techfest.core@iitb.ac.in",
        subject="Techfest Competitions Launch 2026",
        body=(
            "Registrations for all Techfest 2026 flagship competitions are "
            "now open! Early bird slots close on Sunday."
        ),
        category="Events/Cult",
        timestamp="2026-10-18T14:00:00",
    ),
    Email(
        id=4,
        sender="techfest.core@iitb.ac.in",
        subject="AI Hackathon Open-AI",
        body=(
            "This is your chance to participate and win big. "
            "Top teams will also get a PPO from OpenAi."
        ),
        category="Events/Cult",
        timestamp="2026-10-18T14:00:00",
    ),
    Email(
        id=5,
        sender="roots@iitb.ac.in",
        subject="Virasat 2026",
        body=(
            "Virasat 2026 is here. Artist lineup - Ulhas Kashalkar and "
            "Pt. Suresh Talwalkar, Durga Arya - Kathak."
        ),
        category="Events/Cult",
        timestamp="2026-10-18T14:00:00",
    ),
    Email(
        id=6,
        sender="hallmanager_h19@iitb.ac.in",
        subject=(
            "Reminder mail for Registration and tagging of student-owned "
            "cycles in hostel premises at IIT Bombay"
        ),
        body="""Dear Students,

With reference to the earlier emails regarding the registration and tagging of student-owned cycles in hostel premises, it has been observed that a considerable number of cycles are still lying untagged despite the distribution of stickers.

All remaining students are hereby advised to register their cycles and complete the tagging process within the timelines specified below. The schedule shall be strictly adhered to in order to avoid inconvenience at a later stage.

Schedule for Registration, Sticker Distribution and Cycle Verification

Registration of Cycles by Students (Up to 08 November 2026): All students whose cycles have not yet been registered are required to submit their ownership details through the Google Form provided below:
https://forms.gle/UCWgTbLrTzEUtrv78

Printing and Distribution of Stickers to Hall Manager (09–16 November 2026): After the registration deadline, the consolidated data will be forwarded to the Security Section for printing the required cycle stickers and later distributed them to the respective Hostel Managers for further distribution to students.

Collection and Affixing of Stickers (17–19 November 2026): Students shall collect their stickers from the respective Hall Manager's Office and affix them to their cycles within the stipulated period.

Segregation of Untagged Cycles (After 20 November 2026): The hostel-level committees constituted for each hostel, comprising the Hostel Manager (Convener), a PHO representative, Sustainability Champion students and the Maintenance Counsellor, shall identify and segregate cycles that remain untagged. Hall Manager along with PHO staff will identify a location in hostel to keep these untagged cycles and further auction process/scrap procedures will be initiated by the above-mentioned committee of the respective hostel.

Important Instructions

Students must strictly adhere to the above timelines for registration, sticker collection and tagging of their cycles.

Hostel Managers shall widely circulate this communication, monitor compliance and coordinate with the respective hostel-level committees to ensure timely completion of the process.

Students are advised to complete all formalities within the prescribed period. Claims regarding untagged cycles may not be entertained after the prescribed deadline, and such cycles may be processed for disposal in accordance with the applicable Institute procedure.

All students are, therefore, requested to take immediate action and ensure that their cycles are duly registered and tagged within the stipulated timelines. This will help prevent inconvenience and facilitate the systematic clearance of unclaimed cycles from hostel premises before the vacation.

Wardens/Hall Managers of the respective Hostels are requested to ensure compliance with the above timeline for registration of cycles by students of their respective Hostels.

Your cooperation in ensuring strict compliance is solicited.

Thanks and regards""",
        category="Hostel/Mess",
        timestamp="2026-11-16T14:00:00",
    ),
    Email(
        id=7,
        sender="officeieor@iitb.ac.in",
        subject="Endsem TimeTable",
        body="Please access the PDF. Path = 'tt.pdf'.",
        category="Academic",
        timestamp="2026-10-18T14:00:00",
    ),
    Email(
            id=8,
            sender="goldenjublie@iitb.ac.in",
            subject="Golden Jublie Event confirmation",
            body="Please fill the google form if you will attend the event on Golden Jublie event Saturday 26th Nov. Google form - http://docs.google.com/forms/d/e/1FAIpQLSfVfq67T0Y1EnRjEfTq6nGvaeTyKKjffKJtwne7ThGlayiGIw/viewform ",
            category="Academic",
            timestamp="2026-10-18T14:00:00",
        ),

  
]


# 3. Endpoints

@app.get("/")
def home():
    return {
        "message": "Mock IITB Webmail API is running. Go to /docs to test endpoints."
    }


@app.get("/api/mock/webmail", response_model=List[Email])
def get_emails(
    category: Optional[str] = Query(
        None,
        description="Filter emails by category",
    )
):
    """Retrieve emails, optionally filtered by category."""

    if category:
        return [
            email
            for email in MOCK_EMAILS_DB
            if email.category.lower() == category.lower()
        ]

    return MOCK_EMAILS_DB


@app.get("/api/mock/webmail/{email_id}", response_model=Email)
def get_email_by_id(email_id: int):
    """Fetch a single email by its ID."""

    for email in MOCK_EMAILS_DB:
        if email.id == email_id:
            return email

    raise HTTPException(status_code=404, detail="Email not found")


@app.post(
    "/api/mock/webmail",
    response_model=Email,
    status_code=201,
)
def send_email(payload: EmailCreate):
    """Add a new text-only email to the mock inbox."""

    new_email = Email(
        id=max((email.id for email in MOCK_EMAILS_DB), default=0) + 1,
        sender=payload.sender,
        subject=payload.subject,
        body=payload.body,
        category=payload.category or "General",
        timestamp=datetime.now().isoformat(),
    )

    MOCK_EMAILS_DB.append(new_email)

    return new_email
