import os
import pymupdf

from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END, add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    SystemMessage
)
from langchain_core.tools import tool
from langchain_groq import ChatGroq

from dotenv import load_dotenv



@tool
def read_pdf(path: str) -> str:
    """
    Read a PDF document from the given file path.
    Returns the extracted text, including page numbers.
    """

    if not os.path.isfile(path):
        return "Error: PDF file not found."

    if not path.lower().endswith(".pdf"):
        return "Error: Only PDF files are supported."

    all_text = []

    try:
        with pymupdf.open(path) as doc:

            for page_number, page in enumerate(doc, start=1):
                text = page.get_text()

                all_text.append(
                    f"--- Page {page_number} ---\n{text}"
                )

        return "\n\n".join(all_text)

    except Exception as e:
        return f"Error reading PDF: {str(e)}"

@tool
def read_txt(path:str)->str:
    """ Read Email directory and return all the text from the email"""
    
    with open(path,'r') as f:
        z = f.read()

    return z