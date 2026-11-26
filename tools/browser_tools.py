import re
import json
from typing import Any
from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeoutError
from langchain_core.tools import tool



async def get_actual_question_text(question):

    # A real question must contain an input control
    controls = question.locator(
        'input:not([type="hidden"]), '
        'textarea, '
        '[role="textbox"], '
        '[role="radio"], '
        '[role="checkbox"], '
        '[role="listbox"], '
        '[contenteditable="true"]'
    )

    if await controls.count() == 0:
        return None

    # Extract question title only
    title = question.locator(".M7eMe").first

    if await title.count() == 0:
        return None

    text = (await title.inner_text()).strip()

    return text if text else None



async def handle_dropdown(question, answer):

    dropdown = question.get_by_role("listbox")

    if await dropdown.count() == 0:
        return False, "Dropdown not found"

    await dropdown.first.click()

    # Wait for Google Forms dropdown options
    options = question.page.get_by_role("option")

    await options.first.wait_for(state="visible")

    option_count = await options.count()

    for i in range(option_count):

        option = options.nth(i)

        if not await option.is_visible():
            continue

        text = (await option.inner_text()).strip()

        if text == str(answer):
            await option.click()
            return True, "Dropdown selected"

    # If option is not initially rendered, scroll the list
    listbox = question.page.locator(
        '[role="listbox"]'
    ).last

    for _ in range(20):

        await listbox.evaluate(
            "(el) => el.scrollBy(0, 250)"
        )

        await question.page.wait_for_timeout(200)

        options = question.page.get_by_role("option")

        for i in range(await options.count()):
            option = options.nth(i)

            if not await option.is_visible():
                continue

            text = (await option.inner_text()).strip()

            if text == str(answer):
                await option.click()
                return True, "Dropdown selected after scrolling"

    # Close dropdown if answer wasn't found
    await question.page.keyboard.press("Escape")

    return False, f"Option not found: {answer}"


def normalize(text: str) -> str:
    """Normalize question and option text for matching."""
    return re.sub(r"\s+", " ", text).strip().lower()


async def fill_question(question, answer):
    """
    Fill one Google Forms question.
    Returns (success, message).
    """

    # 1. Text and paragraph questions
    textboxes = question.get_by_role("textbox")

    if await textboxes.count() > 0:
        if isinstance(answer, list):
            return False, "Expected a single text answer"

        await textboxes.first.fill(str(answer))

        actual = await textboxes.first.input_value()

        return (
            actual == str(answer),
            "Text entered" if actual == str(answer)
            else "Text verification failed"
        )

    # 2. Radio buttons / linear scales
    radios = question.get_by_role("radio")

    if await radios.count() > 0:
        option = question.get_by_role(
            "radio",
            name=str(answer),
            exact=True
        )

        if await option.count() != 1:
            return False, f"Radio option not found or ambiguous: {answer}"

        await option.click()

        if not await option.is_checked():
            return False, "Radio selection could not be verified"

        return True, "Radio selected"

    # 3. Checkboxes
    checkboxes = question.get_by_role("checkbox")

    if await checkboxes.count() > 0:
        selections = answer if isinstance(answer, list) else [answer]

        for selection in selections:
            option = question.get_by_role(
                "checkbox",
                name=str(selection),
                exact=True
            )

            if await option.count() != 1:
                return False, f"Checkbox option not found or ambiguous: {selection}"

            if not await option.is_checked():
                await option.click()

            if not await option.is_checked():
                return False, f"Checkbox verification failed: {selection}"

        return True, "Checkboxes selected"

    # 4. Google Forms dropdowns
    listboxes = question.get_by_role("listbox")

    if await listboxes.count() > 0:
        return await handle_dropdown(question, answer)

        

    # 5. Date / time and other native input types
    inputs = question.locator(
        'input[type="date"], input[type="time"], '
        'input[type="number"], input[type="email"]'
    )

    if await inputs.count() > 0:
        if isinstance(answer, list):
            return False, "Expected a single input value"

        await inputs.first.fill(str(answer))
        actual = await inputs.first.input_value()

        return (
            actual == str(answer),
            "Input filled" if actual == str(answer)
            else "Input verification failed"
        )

    return False, "Unsupported or unrecognized question type"


async def extract_question_options(question):
    """Extract exact available options from a Google Forms question."""

    # Radio buttons
    radios = question.get_by_role("radio")
    if await radios.count() > 0:
        options = []

        for i in range(await radios.count()):
            option = radios.nth(i)

            label = await option.get_attribute("aria-label")

            if not label:
                label = (await option.inner_text()).strip()

            if not label:
                label = (
                    await option.locator("xpath=..").inner_text()
                ).strip()

            if label:
                options.append(label)

        return "radio", options

    # Checkboxes
    checkboxes = question.get_by_role("checkbox")
    if await checkboxes.count() > 0:
        options = []

        for i in range(await checkboxes.count()):
            option = checkboxes.nth(i)

            label = await option.get_attribute("aria-label")

            if not label:
                label = (await option.inner_text()).strip()

            if not label:
                label = (
                    await option.locator("xpath=..").inner_text()
                ).strip()

            if label:
                options.append(label)

        return "checkbox", options

    # Dropdown
    dropdown = question.get_by_role("listbox")

    if await dropdown.count() > 0:
        await dropdown.first.click()

        options_locator = question.page.get_by_role("option")
        await options_locator.first.wait_for(state="visible")

        options = []

        for i in range(await options_locator.count()):
            option = options_locator.nth(i)

            if await option.is_visible():
                label = (await option.inner_text()).strip()

                if label:
                    options.append(label)

        await question.page.keyboard.press("Escape")

        return "dropdown", options

    # Text input or other question type
    if await question.get_by_role("textbox").count() > 0:
        return "text", []

    return "unknown", []

@tool
async def complete_google_form(
    url: str,
    answers: dict,
    confirm_submit: bool = False
) -> str:
    """
    Fill a Google Form across multiple sections.

    Answers must map question labels to values.
    Lists represent multiple checkbox selections.

    Submits only when confirm_submit=True.
    Unanswered or unsupported questions prevent submission.
    """

    if not isinstance(answers, dict):
        return "Invalid answers: expected a dictionary."

    if not confirm_submit:
        return (
            "Submission not authorized. Obtain explicit "
            "user approval before calling this tool with "
            "confirm_submit=True."
        )

    results = []
    failed = []
    used_keys = set()

    async with async_playwright() as p:

        context = await p.chromium.launch_persistent_context(
            user_data_dir="./google_profile",
            headless=False
        )

        page = await context.new_page()

        try:
            await page.goto(
                url,
                wait_until="domcontentloaded",
                timeout=60000
            )

            await page.wait_for_timeout(1500)

            page_number = 1

            while True:

                print(f"Processing form page {page_number}")

                questions = await page.locator(
                    '[role="listitem"]'
                ).all()

                for question in questions:

                    question_text = await get_actual_question_text(question)

                    # Skip section headings and non-question elements
                    if not question_text:
                        continue

                    print("Actual question:", question_text)

                    normalized_question = normalize(question_text)

                    # Find the most specific matching answer key
                    matching_keys = [
                        key for key in answers
                        if normalize(key) in normalized_question
                        and key not in used_keys
                    ]

                    if len(matching_keys) != 1:
                        failed.append({
                            "question": question_text,
                            "reason": (
                                "No matching answer"
                                if not matching_keys
                                else "Ambiguous answer mapping"
                            )
                        })
                        continue

                    key = matching_keys[0]
                    answer = answers[key]

                    try:
                        success, message = await fill_question(
                            question,
                            answer
                        )

                        if success:
                            used_keys.add(key)

                            results.append({
                                "question": question_text,
                                "answer": answer,
                                "status": message
                            })
                        else:
                            failed.append({
                                "question": question_text,
                                "answer": answer,
                                "reason": message
                            })

                    except Exception as e:
                        failed.append({
                            "question": question_text,
                            "answer": answer,
                            "reason": str(e)
                        })

                
                # Stop if there are any unresolved questions
                if failed:
                    return json.dumps({
                        "status": "incomplete",
                        "filled": results,
                        "failed": failed,
                        "message": "Not submitted. Resolve all questions first."
                    }, indent=2)

                # Navigate to the next section
                next_button = page.get_by_role(
                    "button",
                    name="Next",
                    exact=True
                )

                if await next_button.count() > 0:
                    await next_button.click()
                    await page.wait_for_timeout(1000)
                    page_number += 1
                    continue

                # Final page reached
                break

            # Verify that all supplied answers were used
            unused_keys = set(answers.keys()) - used_keys

            if unused_keys:
                return json.dumps({
                    "status": "incomplete",
                    "filled": results,
                    "unused_answers": list(unused_keys),
                    "message": "Not submitted. Some answers were not matched."
                }, indent=2)

            # Final screenshot for audit
            await page.screenshot(
                path="form_before_submission.png"
            )

            # Submit only after explicit authorization
            submit_button = page.get_by_role(
                "button",
                name="Submit",
                exact=True
            )

            if await submit_button.count() != 1:
                return json.dumps({
                    "status": "not_submitted",
                    "filled": results,
                    "reason": "Submit button missing or ambiguous."
                }, indent=2)

            await submit_button.click()

            # Verify Google Forms confirmation
            try:
                await page.get_by_text(
                    re.compile(
                        r"Your response has been recorded",
                        re.IGNORECASE
                    )
                ).wait_for(timeout=15000)

                return json.dumps({
                    "status": "submitted",
                    "filled": results,
                    "confirmation": "Google Forms confirmed submission."
                }, indent=2)

            except PlaywrightTimeoutError:
                return json.dumps({
                    "status": "submission_unverified",
                    "filled": results,
                    "message": (
                        "Submit was clicked, but a confirmation "
                        "could not be detected. Check the browser "
                        "before attempting another submission."
                    )
                }, indent=2)

        except Exception as e:
            return json.dumps({
                "status": "error",
                "error": str(e),
                "filled": results
            }, indent=2)

        finally:
            await context.close()


@tool
async def inspect_google_form(url: str) -> str:
    """
    Inspect a Google Form across all its sections.
    Return all questions and available options as structured text.
    """

    all_pages = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()

        try:
            await page.goto(url)
            await page.wait_for_load_state("domcontentloaded")

            page_number = 1

            while True:

                await page.wait_for_timeout(1000)

                page_questions = []

                question_elements = await page.locator(
                    '[role="listitem"]'
                ).all()

                for question in question_elements:

                    question_text = await get_actual_question_text(question)

                    if not question_text:
                        continue

                    question_type, options = await extract_question_options(
    question
)

                    page_questions.append({
                        "question": question_text,
                        "type": question_type,
                        "options": options
                    })

                all_pages.append({
                    "page": page_number,
                    "questions": page_questions
                })

                await page.screenshot(
                    path=f"form_page_{page_number}.png"
                )

                next_button = page.get_by_role(
                    "button",
                    name="Next",
                    exact=True
                )

                if await next_button.count() > 0:
                    await next_button.click()
                    page_number += 1
                else:
                    break

        finally:
            await browser.close()

    return json.dumps(all_pages, indent=2)
