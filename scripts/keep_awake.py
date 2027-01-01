"""Open the live app in a browser so Streamlit Cloud counts a visit, waking it if asleep."""

from contextlib import suppress

from playwright.sync_api import TimeoutError, sync_playwright

URL = "https://formula-analyst.streamlit.app/"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL)
    # Streamlit draws this button a while after the page loads, so wait for it.
    with suppress(TimeoutError):  # No button: already awake.
        page.get_by_text("Yes, get this app back up!").click(timeout=30_000)
    # Fails the run if the app never renders, so a broken app shows up as a red check.
    app = page.frame_locator("iframe[title='streamlitApp']")
    app.get_by_text("Round ").first.wait_for(timeout=240_000)
    browser.close()
