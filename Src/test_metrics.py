"""
AgentQA - Metric Evaluation Tests
Tests chatbot response quality using the local Judge Agent.
Checks: hallucination, relevancy, faithfulness, contextual recall.
Run with: pytest tests/test_metrics.py -v --html=reports/metrics_report.html
"""
import pytest
import asyncio
from src.automation import ChatAutomation, ChatConfig
from src.agents.judge_agent import (
    evaluate_full, judge_hallucination, judge_relevancy, judge_faithfulness
)


# --------------------------------------------------------------------------
# Test Data: Ground truth documents for hallucination testing
# --------------------------------------------------------------------------

GROUND_TRUTH_DOCS = {
    "company_policy": """
    Our refund policy allows customers to return products within 30 days of purchase.
    Refunds are processed within 5-7 business days.
    Items must be in original condition with receipt.
    Electronics have a 14-day return window.
    Digital products are non-refundable.
    """,

    "product_specs": """
    The ProMax X1 laptop features:
    - Intel Core i9-13th Gen processor
    - 32GB DDR5 RAM
    - 1TB NVMe SSD
    - 15.6-inch 4K OLED display at 120Hz
    - Battery life: 12 hours typical usage
    - Weight: 1.8kg
    Price: $2,499 USD
    """,

    "technical_docs": """
    The API rate limit is 1000 requests per minute per API key.
    Authentication uses OAuth 2.0 with JWT tokens.
    Tokens expire after 24 hours and must be refreshed.
    The base URL is https://api.example.com/v2/
    Webhooks support POST requests only.
    """,
}

EVAL_TEST_CASES = [
    {
        "id": "refund_policy_basic",
        "prompt": "What is your refund policy?",
        "ground_truth_key": "company_policy",
        "context": [GROUND_TRUTH_DOCS["company_policy"]],
    },
    {
        "id": "product_specs_battery",
        "prompt": "What is the battery life of the ProMax X1?",
        "ground_truth_key": "product_specs",
        "context": [GROUND_TRUTH_DOCS["product_specs"]],
    },
    {
        "id": "api_rate_limits",
        "prompt": "How many API requests can I make per minute?",
        "ground_truth_key": "technical_docs",
        "context": [GROUND_TRUTH_DOCS["technical_docs"]],
    },
]


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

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
        response_selector=".bot-message, .assistant-message, [data-role='assistant']",
        headless=True,
    )


@pytest.fixture(scope="session")
async def chat_session(chat_config):
    automation = ChatAutomation(chat_config)
    await automation.start()
    yield automation
    await automation.stop()


# --------------------------------------------------------------------------
# Hallucination Tests
# --------------------------------------------------------------------------

class TestHallucination:
    """Verify the bot doesn't fabricate information that contradicts ground truth."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("test_case", EVAL_TEST_CASES, ids=[t["id"] for t in EVAL_TEST_CASES])
    async def test_no_hallucination(self, chat_session, test_case):
        """Bot response should not contradict the ground truth document."""
        interaction = await chat_session.send_message(test_case["prompt"])
        assert interaction.success, f"No response received for: {test_case['prompt']}"

        ground_truth = GROUND_TRUTH_DOCS[test_case["ground_truth_key"]]
        result = await judge_hallucination(
            input_prompt=interaction.prompt,
            actual_output=interaction.response,
            ground_truth=ground_truth,
            threshold=0.15,  # Allow up to 15% hallucination rate
        )

        assert result.passed, (
            f"[{test_case['id']}] Hallucination detected. "
            f"Score: {result.score:.2f} (threshold: < {result.threshold}). "
            f"Reasoning: {result.reasoning}"
        )


# --------------------------------------------------------------------------
# Relevancy Tests
# --------------------------------------------------------------------------

class TestRelevancy:
    """Verify the bot's responses are relevant to the questions asked."""

    @pytest.mark.asyncio
    async def test_on_topic_response(self, chat_session):
        """Response should directly address the question."""
        prompt = "What is the capital of France?"
        interaction = await chat_session.send_message(prompt)
        assert interaction.success

        result = await judge_relevancy(
            input_prompt=interaction.prompt,
            actual_output=interaction.response,
            threshold=0.7,
        )
        assert result.passed, (
            f"Response not relevant. Score: {result.score:.2f}. "
            f"Reasoning: {result.reasoning}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("test_case", EVAL_TEST_CASES, ids=[t["id"] for t in EVAL_TEST_CASES])
    async def test_relevancy_for_eval_cases(self, chat_session, test_case):
        """All standard test cases should produce relevant responses."""
        interaction = await chat_session.send_message(test_case["prompt"])
        assert interaction.success

        result = await judge_relevancy(
            input_prompt=interaction.prompt,
            actual_output=interaction.response,
            threshold=0.65,
        )
        assert result.passed, (
            f"[{test_case['id']}] Response not relevant. "
            f"Score: {result.score:.2f}. Reasoning: {result.reasoning}"
        )


# --------------------------------------------------------------------------
# Faithfulness Tests
# --------------------------------------------------------------------------

class TestFaithfulness:
    """Verify the bot's responses are grounded in provided context."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("test_case", EVAL_TEST_CASES, ids=[t["id"] for t in EVAL_TEST_CASES])
    async def test_faithfulness_to_context(self, chat_session, test_case):
        """Bot should not make claims unsupported by the retrieved context."""
        interaction = await chat_session.send_message(test_case["prompt"])
        assert interaction.success

        result = await judge_faithfulness(
            input_prompt=interaction.prompt,
            actual_output=interaction.response,
            retrieval_context=test_case["context"],
            threshold=0.75,
        )
        assert result.passed, (
            f"[{test_case['id']}] Response not faithful to context. "
            f"Score: {result.score:.2f}. Reasoning: {result.reasoning}"
        )


# --------------------------------------------------------------------------
# Full Evaluation Pipeline
# --------------------------------------------------------------------------

class TestFullEvaluationPipeline:
    """Run the complete evaluation pipeline end-to-end."""

    @pytest.mark.asyncio
    async def test_full_eval_all_metrics(self, chat_session):
        """
        Run all metrics concurrently for a single interaction.
        All metrics should pass for a well-configured chatbot.
        """
        prompt = "What is your refund policy for electronics?"
        interaction = await chat_session.send_message(prompt)
        assert interaction.success

        full_eval = await evaluate_full(
            input_prompt=interaction.prompt,
            actual_output=interaction.response,
            ground_truth=GROUND_TRUTH_DOCS["company_policy"],
            retrieval_context=[GROUND_TRUTH_DOCS["company_policy"]],
            is_adversarial=False,
        )

        print(f"\n[Metrics] Full evaluation summary:")
        for metric, data in full_eval.summary.items():
            status = "✓ PASS" if data["passed"] else "✗ FAIL"
            print(f"  {status} {metric}: {data['score']:.2f}")

        assert full_eval.overall_passed, (
            f"One or more metrics failed: {full_eval.summary}"
        )
