from pathlib import Path
from typing import Optional
import re
import textwrap
import pymupdf
from langchain_core.tools import tool

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_NOC_TEMPLATE = BASE_DIR / "documents" / "visa_form.pdf"
OUTPUT_DIR = BASE_DIR / "generated_forms"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _draw(
    page: pymupdf.Page,
    xy: tuple[float, float],
    value: str,
    fontsize: float = 9.0,
    max_chars: Optional[int] = None,
    line_height: float = 12.0,
) -> bool:
    if not value:
        return False
    x, y = xy
    text = str(value).strip()
    if max_chars and len(text) > max_chars:
        lines = textwrap.wrap(text, width=max_chars)
        for i, line in enumerate(lines[:3]):
            page.insert_text(
                pymupdf.Point(x, y + i * line_height),
                line,
                fontsize=fontsize,
                color=(0, 0, 0.55),
            )
    else:
        page.insert_text(pymupdf.Point(x, y), text, fontsize=fontsize, color=(0, 0, 0.55))
    return True


@tool
def fill_iitb_conference_noc_pdf(
    student_name: str,
    roll_no: str,
    academic_unit: str,
    programme: str,
    prog_category: str,
    date_of_joining: str,
    current_sem_reg_date: str,
    passport_no: str,
    supervisor_1: str,
    conference_name: str,
    organizing_institute: str,
    conf_from_date: str,
    conf_to_date: str,
    venue_city_country: str,
    justification: str,
    sanctioned_amount_rs: str,
    sanctioned_amount_words: str,
    request_advance: bool = False,
    additional_funding_org: str = "None",
    prev_assistance_availed: str = "NO",
    prev_assistance_settled: str = "N/A",
    last_conference_details: str = "None",
    supervisor_2: str = "",
    co_supervisor_1: str = "",
    co_supervisor_2: str = "",
    phd_confirmation_date: str = "",
    last_aps_date: str = "",
    pre_synopsis_date: str = "",
    synopsis_thesis_date: str = "",
    form_date: str = "",
    template_path: Optional[str] = None,
) -> str:
    """
    Fill the official IIT Bombay 'NOC for Visa and Advance Grant for International Conference' PDF
    using calibrated coordinates and return the saved file path ready for printing.
    """
    pdf_in = Path(template_path) if template_path else DEFAULT_NOC_TEMPLATE
    if not pdf_in.exists():
        return f"Template PDF not found at {pdf_in}"

    doc = pymupdf.open(str(pdf_in))
    p1 = doc[0]
    p2 = doc[1]

    # Calibrated against debug_grid.pdf (Page 1)
    P1_COORDS = {
            "academic_unit": (300, 138),
            "chk_noc": (40, 174),
            "chk_advance": (40, 178),
            "form_date": (500, 215),
            "student_name": (130, 265),
            "roll_no": (350, 265),
            "programme": (128, 285),
            "prog_category": (495, 295),
            "date_of_joining": (110, 315),
            "current_sem_reg_date": (476, 315),
            "passport_no": (135, 329),
            "phd_confirmation_date": (205, 385),
            "last_aps_date": (505, 355),
            "pre_synopsis_date": (405, 381),
            "synopsis_thesis_date": (435, 405),
            "supervisor_1": (122, 434),
            "supervisor_2": (122, 456),
            "co_supervisor_1": (395, 434),
            "co_supervisor_2": (395, 456),
            "conference_name": (200, 525),
            "organizing_institute": (50, 600),
            "conf_from_date": (320, 575),
            "conf_to_date": (450, 575),
            "venue_city_country": (410, 620),
            "justification": (205, 650),
            "additional_funding_org": (50, 725),
            "sanctioned_amount_rs": (350, 695),
            "sanctioned_amount_words": (300, 720),
        }
    # Calibrated against debug_grid.pdf (Page 2)
    P2_COORDS = {
        "prev_assistance_availed": (420, 175),
        "prev_assistance_settled": (420, 201),
        "last_conference_details": (92, 240),
        "sig_supervisor_1": (118, 444),
        "sig_supervisor_2": (356, 444),
    }

    filled_count = 0

    p1_entries = [
        ("academic_unit", academic_unit, 9.0, 28),
        ("chk_noc", "X", 10.0, None),
        ("chk_advance", "X" if request_advance else "", 10.0, None),
        ("form_date", form_date, 9.0, None),
        ("student_name", student_name, 9.0, None),
        ("roll_no", roll_no, 9.0, None),
        ("programme", programme, 9.0, None),
        ("prog_category", prog_category, 9.0, None),
        ("date_of_joining", date_of_joining, 9.0, None),
        ("current_sem_reg_date", current_sem_reg_date, 9.0, None),
        ("passport_no", passport_no, 9.0, None),
        ("phd_confirmation_date", phd_confirmation_date, 9.0, None),
        ("last_aps_date", last_aps_date, 9.0, None),
        ("pre_synopsis_date", pre_synopsis_date, 9.0, None),
        ("synopsis_thesis_date", synopsis_thesis_date, 9.0, None),
        ("supervisor_1", supervisor_1, 9.0, None),
        ("supervisor_2", supervisor_2, 9.0, None),
        ("co_supervisor_1", co_supervisor_1, 9.0, None),
        ("co_supervisor_2", co_supervisor_2, 9.0, None),
        ("conference_name", conference_name, 9.0, 52),
        ("organizing_institute", organizing_institute, 8.5, 48),
        ("conf_from_date", conf_from_date, 8.5, None),
        ("conf_to_date", conf_to_date, 8.5, None),
        ("venue_city_country", venue_city_country, 8.5, 20),
        ("justification", justification, 8.5, 58),
        ("additional_funding_org", additional_funding_org, 8.5, 42),
        ("sanctioned_amount_rs", sanctioned_amount_rs, 9.0, None),
        ("sanctioned_amount_words", sanctioned_amount_words, 8.5, 62),
    ]

    for key, val, fsize, wrap_w in p1_entries:
        if _draw(p1, P1_COORDS[key], val, fontsize=fsize, max_chars=wrap_w, line_height=13.0):
            filled_count += 1

    p2_entries = [
        ("prev_assistance_availed", prev_assistance_availed, 9.0, None),
        ("prev_assistance_settled", prev_assistance_settled, 9.0, None),
        ("last_conference_details", last_conference_details, 8.5, 75),
        ("sig_supervisor_1", f"Prof. {supervisor_1}" if supervisor_1 else "", 9.0, None),
        ("sig_supervisor_2", f"Prof. {supervisor_2}" if supervisor_2 else "", 9.0, None),
    ]

    for key, val, fsize, wrap_w in p2_entries:
        if _draw(p2, P2_COORDS[key], val, fontsize=fsize, max_chars=wrap_w, line_height=13.0):
            filled_count += 1

    safe_roll = re.sub(r"[^A-Za-z0-9_-]", "_", roll_no or "student")
    out_path = OUTPUT_DIR / f"IITB_Conference_NOC_{safe_roll}.pdf"
    doc.save(str(out_path))
    doc.close()

    return f"Filled PDF ({filled_count} fields populated) saved at: {out_path}"