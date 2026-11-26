import re
import json
from typing import Any
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
from langchain_core.tools import tool
import requests

WEBMAIL_API_URL = "http://127.0.0.1:8000/api/mock/webmail"

@tool
def fetch_all_emails():
    " Fetch all available mails from REST api endpoint and return a list of mails"
    response = requests.get(WEBMAIL_API_URL)
    emails = response.json()

    return emails


import httpx
from langchain_core.tools import tool



@tool
async def send_email_tool(
    sender: str,
    subject: str,
    body: str,
    category: str = "General"
) -> str:
    """
    Send or post an email via the IITB Webmail API.
    Only call this tool AFTER the user has explicitly approved the email draft.
    
    Args:
        sender: The sender's email address (e.g., siddhesh.madkaikar@iitb.ac.in).
        subject: The subject line of the email.
        body: The full body text of the email (include recipient details in the body if needed).
        category: Email category (e.g., 'Academic', 'Hostel/Mess', 'Events/Cult', 'General').
    """
    payload = {
        "sender": sender,
        "subject": subject,
        "body": body,
        "category": category
    }

    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(WEBMAIL_API_URL, json=payload, timeout=10.0)
            response.raise_for_status()
            data = response.json()
            return f"Email sent successfully! ID: {data['id']}, Timestamp: {data['timestamp']}"
        except httpx.HTTPError as e:
            return f"Failed to send email: {str(e)}"