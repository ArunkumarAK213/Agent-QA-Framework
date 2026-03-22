"""
AgentQA - Self-Healing Locators
AI-driven element recovery when CSS selectors break between builds.
Uses a priority cascade: exact selector → ARIA → text → visual fallback.
"""
import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Optional
from playwright.async_api import Page, Locator, TimeoutError as PlaywrightTimeout


class LocatorStrategy(Enum):
    CSS_EXACT = "css_exact"
    ARIA_ROLE = "aria_role"
    TEXT_CONTENT = "text_content"
    PLACEHOLDER = "placeholder"
    TEST_ID = "test_id"
    VISUAL_FALLBACK = "visual_fallback"


@dataclass
class LocatorConfig:
    """Configuration for a UI element with fallback strategies."""
    name: str                          # Human-readable element name
    css: str                           # Primary CSS selector
    aria_role: Optional[str] = None    # ARIA role fallback
    aria_name: Optional[str] = None    # ARIA accessible name
    text: Optional[str] = None         # Visible text content fallback
    placeholder: Optional[str] = None  # Input placeholder text
    test_id: Optional[str] = None      # data-testid attribute fallback
    timeout_ms: int = 5000


@dataclass
class LocatorResult:
    element: Optional[Locator]
    strategy_used: LocatorStrategy
    success: bool
    element_name: str
    fallback_used: bool = False
    error: Optional[str] = None


# Default chat UI element configs — override in config/targets.yaml
CHAT_ELEMENTS = {
    "input_box": LocatorConfig(
        name="Chat input box",
        css="[data-testid='chat-input']",
        aria_role="textbox",
        aria_name="Message",
        placeholder="Type a message",
        test_id="chat-input",
    ),
    "send_button": LocatorConfig(
        name="Send button",
        css="button[data-testid='send-button']",
        aria_role="button",
        aria_name="Send",
        text="Send",
        test_id="send-button",
    ),
    "response_container": LocatorConfig(
        name="Bot response container",
        css=".bot-message, .assistant-message, [data-role='assistant']",
        aria_role="article",
        text=None,
    ),
    "conversation_history": LocatorConfig(
        name="Conversation history",
        css=".conversation, .chat-history, #messages",
        aria_role="log",
    ),
}


class SelfHealingLocator:
    """
    Tries to find a UI element using a cascade of strategies.
    If the primary CSS selector fails, it automatically falls back through
    ARIA roles, text content, placeholder, and test-id attributes.
    """

    def __init__(self, page: Page, verbose: bool = True):
        self.page = page
        self.verbose = verbose
        self._heal_log: list[dict] = []

    def _log(self, msg: str):
        if self.verbose:
            print(f"[Locator] {msg}")

    async def _try_locate(self, config: LocatorConfig) -> LocatorResult:
        """Try each strategy in order, return the first that succeeds."""

        # Strategy 1: Exact CSS
        try:
            loc = self.page.locator(config.css).first
            await loc.wait_for(state="attached", timeout=config.timeout_ms)
            self._log(f"✓ '{config.name}' found via CSS: {config.css}")
            return LocatorResult(
                element=loc, strategy_used=LocatorStrategy.CSS_EXACT,
                success=True, element_name=config.name
            )
        except PlaywrightTimeout:
            self._log(f"✗ CSS selector failed for '{config.name}': {config.css}")

        # Strategy 2: ARIA role + name
        if config.aria_role:
            try:
                kwargs = {}
                if config.aria_name:
                    kwargs["name"] = config.aria_name
                loc = self.page.get_by_role(config.aria_role, **kwargs).first
                await loc.wait_for(state="attached", timeout=config.timeout_ms)
                self._log(f"⚕ '{config.name}' HEALED via ARIA role='{config.aria_role}'")
                self._record_heal(config, LocatorStrategy.ARIA_ROLE)
                return LocatorResult(
                    element=loc, strategy_used=LocatorStrategy.ARIA_ROLE,
                    success=True, element_name=config.name, fallback_used=True
                )
            except PlaywrightTimeout:
                self._log(f"✗ ARIA fallback failed for '{config.name}'")

        # Strategy 3: Visible text content
        if config.text:
            try:
                loc = self.page.get_by_text(config.text, exact=False).first
                await loc.wait_for(state="attached", timeout=config.timeout_ms)
                self._log(f"⚕ '{config.name}' HEALED via text='{config.text}'")
                self._record_heal(config, LocatorStrategy.TEXT_CONTENT)
                return LocatorResult(
                    element=loc, strategy_used=LocatorStrategy.TEXT_CONTENT,
                    success=True, element_name=config.name, fallback_used=True
                )
            except PlaywrightTimeout:
                self._log(f"✗ Text fallback failed for '{config.name}'")

        # Strategy 4: Input placeholder
        if config.placeholder:
            try:
                loc = self.page.get_by_placeholder(config.placeholder).first
                await loc.wait_for(state="attached", timeout=config.timeout_ms)
                self._log(f"⚕ '{config.name}' HEALED via placeholder='{config.placeholder}'")
                self._record_heal(config, LocatorStrategy.PLACEHOLDER)
                return LocatorResult(
                    element=loc, strategy_used=LocatorStrategy.PLACEHOLDER,
                    success=True, element_name=config.name, fallback_used=True
                )
            except PlaywrightTimeout:
                self._log(f"✗ Placeholder fallback failed for '{config.name}'")

        # Strategy 5: data-testid
        if config.test_id:
            try:
                loc = self.page.get_by_test_id(config.test_id).first
                await loc.wait_for(state="attached", timeout=config.timeout_ms)
                self._log(f"⚕ '{config.name}' HEALED via data-testid='{config.test_id}'")
                self._record_heal(config, LocatorStrategy.TEST_ID)
                return LocatorResult(
                    element=loc, strategy_used=LocatorStrategy.TEST_ID,
                    success=True, element_name=config.name, fallback_used=True
                )
            except PlaywrightTimeout:
                self._log(f"✗ test-id fallback failed for '{config.name}'")

        # All strategies exhausted
        return LocatorResult(
            element=None, strategy_used=LocatorStrategy.VISUAL_FALLBACK,
            success=False, element_name=config.name,
            error=f"All {5} locator strategies failed for '{config.name}'. "
                  f"Inspect the page and update config/targets.yaml."
        )

    def _record_heal(self, config: LocatorConfig, strategy: LocatorStrategy):
        """Log healing events for reporting."""
        self._heal_log.append({
            "element": config.name,
            "primary_css": config.css,
            "healed_via": strategy.value,
        })

    async def get(self, element_key: str, custom_config: Optional[LocatorConfig] = None) -> LocatorResult:
        """
        Locate a named element. Pass element_key from CHAT_ELEMENTS
        or provide a custom LocatorConfig.
        """
        config = custom_config or CHAT_ELEMENTS.get(element_key)
        if not config:
            raise ValueError(f"Unknown element key: '{element_key}'. "
                             f"Available: {list(CHAT_ELEMENTS.keys())}")
        return await self._try_locate(config)

    @property
    def heal_report(self) -> list[dict]:
        """Return a list of all healing events that occurred during this session."""
        return self._heal_log
