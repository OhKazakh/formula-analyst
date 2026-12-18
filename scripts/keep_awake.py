"""Open the live app in a browser so Streamlit Cloud counts a visit, waking it if asleep."""

from playwright.sync_api import sync_playwright

URL = "https://formula-analyst.streamlit.app/"

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL)
    wake = page.get_by_text("Yes, get this app back up!")
    if wake.count():
        wake.click()
    # Fails the run if the app never renders, so a broken app shows up as a red check.
    app = page.frame_locator("iframe[title='streamlitApp']")
    app.get_by_text("Round ").first.wait_for(timeout=240_000)
    browser.close()
