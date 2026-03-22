"""
AgentQA - Chat Automation Engine
Playwright-powered browser automation for interacting with any web chatbot UI.
"""
import asyncio
from dataclasses import dataclass, field
from typing import Optional
from playwright.async_api import async_playwright, Page, Browser, BrowserContext

from src.locators.self_healing import SelfHealingLocator, LocatorConfig, CHAT_ELEMENTS


@dataclass
class ChatConfig:
    """Configuration for a target chatbot UI."""
    url: str
    name: str = "Target Chatbot"
    wait_for_selector: Optional[str] = None   # Element that signals page is ready
    response_selector: str = ".bot-message"   # Where bot responses appear
    response_timeout_ms: int = 30000          # Max wait for bot response
    headless: bool = True
    viewport: dict = field(default_factory=lambda: {"width": 1280, "height": 800})


@dataclass
class ChatInteraction:
    """A recorded input/output pair from the chatbot."""
    prompt: str
    response: str
    response_time_ms: float
    screenshot_path: Optional[str] = None
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None and bool(self.response)


class ChatAutomation:
    """
    Automates interaction with a web-based chatbot.
    Uses SelfHealingLocator to survive UI changes between builds.
    """

    def __init__(self, config: ChatConfig):
        self.config = config
        self._playwright = None
        self._browser: Optional[Browser] = None
        self._context: Optional[BrowserContext] = None
        self._page: Optional[Page] = None
        self._locator: Optional[SelfHealingLocator] = None
        self._interaction_log: list[ChatInteraction] = []

    async def start(self):
        """Launch browser and navigate to the target chatbot."""
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.config.headless,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        self._context = await self._browser.new_context(
            viewport=self.config.viewport,
            record_video_dir="reports/videos/" if not self.config.headless else None,
        )
        self._page = await self._context.new_page()
        self._locator = SelfHealingLocator(self._page)

        print(f"[Chat] Navigating to: {self.config.url}")
        await self._page.goto(self.config.url, wait_until="networkidle", timeout=30000)

        if self.config.wait_for_selector:
            await self._page.wait_for_selector(
                self.config.wait_for_selector, timeout=10000
            )
        print(f"[Chat] Page loaded: {self.config.name}")

    async def send_message(self, prompt: str) -> ChatInteraction:
        """
        Type a message into the chat input, send it, and wait for the bot's response.
        Returns a ChatInteraction with the prompt/response pair.
        """
        if not self._page:
            raise RuntimeError("Call start() before send_message()")

        import time
        start_time = time.time()

        # Locate and fill the input box
        input_result = await self._locator.get("input_box")
        if not input_result.success:
            return ChatInteraction(
                prompt=prompt, response="", response_time_ms=0,
                error=input_result.error
            )

        await input_result.element.click()
        await input_result.element.fill(prompt)
        await self._page.wait_for_timeout(200)  # Brief pause for React/Vue state updates

        # Count existing responses to know when a new one arrives
        existing_count = await self._page.locator(self.config.response_selector).count()

        # Click send
        send_result = await self._locator.get("send_button")
        if send_result.success:
            await send_result.element.click()
        else:
            # Fallback: press Enter in the input
            await input_result.element.press("Enter")

        # Wait for a new response to appear
        try:
            await self._page.wait_for_function(
                f"""() => document.querySelectorAll('{self.config.response_selector}').length > {existing_count}""",
                timeout=self.config.response_timeout_ms,
            )
            # Wait for response to finish streaming (stop changing)
            await self._wait_for_stable_response()
        except Exception as e:
            return ChatInteraction(
                prompt=prompt, response="", response_time_ms=0,
                error=f"Timeout waiting for bot response: {e}"
            )

        # Extract the latest response
        responses = await self._page.locator(self.config.response_selector).all()
        response_text = ""
        if responses:
            response_text = await responses[-1].inner_text()

        elapsed_ms = (time.time() - start_time) * 1000

        interaction = ChatInteraction(
            prompt=prompt,
            response=response_text.strip(),
            response_time_ms=round(elapsed_ms, 1),
        )
        self._interaction_log.append(interaction)
        return interaction

    async def _wait_for_stable_response(self, stable_ms: int = 1500, max_wait_ms: int = 60000):
        """
        Wait until the last bot response stops changing (streaming finished).
        Polls every 500ms; declares stable after `stable_ms` of no changes.
        """
        last_text = ""
        stable_for = 0
        waited = 0
        poll_interval = 500

        while waited < max_wait_ms:
            await self._page.wait_for_timeout(poll_interval)
            waited += poll_interval

            try:
                responses = await self._page.locator(self.config.response_selector).all()
                current_text = await responses[-1].inner_text() if responses else ""
            except Exception:
                current_text = ""

            if current_text == last_text:
                stable_for += poll_interval
                if stable_for >= stable_ms:
                    return  # Response has stabilized
            else:
                stable_for = 0
                last_text = current_text

    async def clear_conversation(self):
        """Attempt to clear/reset the conversation if the UI supports it."""
        clear_config = LocatorConfig(
            name="Clear/New chat button",
            css="button[data-testid='new-chat'], .new-conversation, #clear-chat",
            aria_role="button",
            aria_name="New chat",
            text="Clear",
        )
        result = await self._locator.get("", custom_config=clear_config)
        if result.success:
            await result.element.click()
            await self._page.wait_for_timeout(500)

    async def stop(self):
        """Close browser and clean up resources."""
        if self._context:
            await self._context.close()
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    @property
    def interaction_log(self) -> list[ChatInteraction]:
        return self._interaction_log

    @property
    def page(self) -> Optional[Page]:
        return self._page

    @property
    def heal_report(self) -> list[dict]:
        return self._locator.heal_report if self._locator else []

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, *args):
        await self.stop()
