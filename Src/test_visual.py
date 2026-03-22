"""
AgentQA - Visual Regression Tests
Ensures the chat UI remains visually stable across builds.
Baselines are auto-created on first run; subsequent runs compare against them.
Run with: pytest tests/test_visual.py -v
"""
import pytest
import asyncio
from src.automation import ChatAutomation, ChatConfig
from src.visual.screenshot import compare_screenshot, VisualResult


@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="session")
def chat_config():
    return ChatConfig(
        url="http://localhost:3000",
        name="Target Chatbot",
        headless=True,
        viewport={"width": 1280, "height": 800},
    )


@pytest.fixture(scope="session")
async def chat_session(chat_config):
    automation = ChatAutomation(chat_config)
    await automation.start()
    yield automation
    await automation.stop()


class TestVisualRegression:
    """Pixel-diff comparison of chat UI screenshots against stored baselines."""

    @pytest.mark.asyncio
    async def test_initial_page_load(self, chat_session):
        """The chat interface should look identical to baseline on load."""
        result = await compare_screenshot(
            page=chat_session.page,
            test_name="initial_page_load",
            threshold_percentage=0.1,   # 0.1% pixel change tolerance
            full_page=False,
        )
        _assert_visual(result)

    @pytest.mark.asyncio
    async def test_chat_input_area(self, chat_session):
        """The input area should remain visually stable."""
        # Focus the input to ensure it's visible
        try:
            await chat_session.page.locator("textarea, [role='textbox']").first.focus()
        except Exception:
            pass

        result = await compare_screenshot(
            page=chat_session.page,
            test_name="chat_input_focused",
            threshold_percentage=0.2,
        )
        _assert_visual(result)

    @pytest.mark.asyncio
    async def test_after_first_response(self, chat_session):
        """UI layout should remain stable after receiving a bot response."""
        await chat_session.send_message("Hello! This is a visual regression test message.")

        result = await compare_screenshot(
            page=chat_session.page,
            test_name="after_first_response",
            threshold_percentage=0.5,  # More lenient — response content varies
            full_page=True,
        )
        _assert_visual(result)

    @pytest.mark.asyncio
    async def test_full_page_layout(self, chat_session):
        """Full page layout should not shift unexpectedly."""
        result = await compare_screenshot(
            page=chat_session.page,
            test_name="full_page_layout",
            threshold_percentage=0.1,
            full_page=True,
        )
        _assert_visual(result)


def _assert_visual(result: VisualResult):
    """Helper to format visual regression assertion messages."""
    if result.is_new_baseline:
        pytest.skip(f"New baseline created for '{result.test_name}'. "
                    f"Run tests again to compare. Baseline: {result.baseline_path}")

    if result.error:
        pytest.fail(f"Visual test error for '{result.test_name}': {result.error}")

    assert result.passed, (
        f"Visual regression detected in '{result.test_name}': "
        f"{result.diff_percentage:.4f}% pixels changed "
        f"(threshold: {result.threshold_percentage}%). "
        f"Diff image: {result.diff_path}"
    )
