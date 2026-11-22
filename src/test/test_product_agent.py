
import json
from types import SimpleNamespace

import pytest

from pydantic import ValidationError
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from agents.product_agent import (
    create_product_agent_tool,
    create_mcp_search_products_tool,
    create_mcp_search_product_knowledge_tool,
)

from schemas.product import ProductAgentResponse


@pytest.fixture
def anyio_backend():
    return "asyncio"


# ========================================
# MOCK OBJECTS
# ========================================

class FakeProductAgent:

    def __init__(self, result):
        self.result = result
        self.received_input = None
        self.received_context = None

    async def ainvoke(self, input, context=None):
        self.received_input = input
        self.received_context = context

        return self.result


class FakeMCPTool:

    def __init__(self, result):
        self.result = result
        self.received_input = None

    async def ainvoke(self, input):
        self.received_input = input
        return self.result


def create_runtime(selected_product_id=None):
    return SimpleNamespace(
        state={
            "selected_product_id": selected_product_id,
        },
        context={
            "cart_api_token": None,
        },
        tool_call_id="test-call-123",
    )


def create_product_response(
    selected_product_id=42,
    candidate_ids=None,
    status="found",
):
    if candidate_ids is None:
        candidate_ids = [42] if status == "found" else []

    return ProductAgentResponse(
        status=status,
        message="Product agent test response.",
        candidate_ids=candidate_ids,
        selected_product_id=selected_product_id,
    )


# ========================================
# PRODUCT AGENT WRAPPER TESTS
# ========================================

@pytest.mark.anyio
async def test_product_agent_receives_supervisor_state():

    product_agent = FakeProductAgent({
        "structured_response": create_product_response(42),
        "selected_product_id": 42,
    })

    product_tool = create_product_agent_tool(product_agent)

    runtime = create_runtime(selected_product_id=10)

    result = await product_tool.coroutine(
        task="Find a black hoodie.",
        runtime=runtime,
    )

    # Supervisor state must reach Product Agent.
    assert (
        product_agent.received_input["selected_product_id"] == 10
    )

    # Cart authorization context is not needed by Product Agent.
    assert product_agent.received_context is None

    assert isinstance(result, Command)


@pytest.mark.anyio
async def test_product_agent_returns_structured_response():

    response = create_product_response(
        selected_product_id=42,
    )

    product_agent = FakeProductAgent({
        "structured_response": response,
        "selected_product_id": 42,
    })

    product_tool = create_product_agent_tool(product_agent)

    result = await product_tool.coroutine(
        task="Select product 42.",
        runtime=create_runtime(),
    )

    # Check updated graph state.
    assert result.update["selected_product_id"] == 42

    # Check wrapper message.
    message = result.update["messages"][0]

    assert isinstance(message, ToolMessage)
    assert message.tool_call_id == "test-call-123"

    # Check structured JSON.
    payload = json.loads(message.content)

    assert payload["status"] == "found"
    assert payload["candidate_ids"] == [42]
    assert payload["selected_product_id"] == 42


@pytest.mark.anyio
async def test_product_agent_can_clear_selected_product():

    response = create_product_response(
        selected_product_id=None,
        candidate_ids=[],
        status="not_found",
    )

    product_agent = FakeProductAgent({
        "structured_response": response,
        "selected_product_id": None,
    })

    product_tool = create_product_agent_tool(product_agent)

    result = await product_tool.coroutine(
        task="Clear the selected product.",
        runtime=create_runtime(selected_product_id=42),
    )

    assert result.update["selected_product_id"] is None

    message = result.update["messages"][0]
    payload = json.loads(message.content)

    assert payload["status"] == "not_found"
    assert payload["selected_product_id"] is None


@pytest.mark.anyio
async def test_product_agent_rejects_invalid_response():

    product_agent = FakeProductAgent({
        "structured_response": None,
        "selected_product_id": None,
    })

    product_tool = create_product_agent_tool(product_agent)

    with pytest.raises(
        RuntimeError,
        match="invalid structured response",
    ):
        await product_tool.coroutine(
            task="Find a product.",
            runtime=create_runtime(),
        )


# ========================================
# MCP SEARCH TOOL TESTS
# ========================================

@pytest.mark.anyio
async def test_search_products_clears_previous_selection():

    mcp_tool = FakeMCPTool([
        {
            "type": "text",
            "text": "Found Oversized Black Hoodie.",
        }
    ])

    search_tool = create_mcp_search_products_tool(mcp_tool)

    result = await search_tool.coroutine(
        search="oversized black hoodie",
        runtime=create_runtime(selected_product_id=42),
    )

    assert mcp_tool.received_input == {
        "query": "oversized black hoodie",
        "limit": 5,
    }

    assert isinstance(result, Command)
    assert result.update["selected_product_id"] is None

    message = result.update["messages"][0]

    assert isinstance(message, ToolMessage)
    assert message.content == "Found Oversized Black Hoodie."


@pytest.mark.anyio
async def test_search_product_knowledge_clears_previous_selection():

    mcp_tool = FakeMCPTool([
        {
            "type": "text",
            "text": "Found lightweight cotton hoodie candidates.",
        }
    ])

    search_tool = create_mcp_search_product_knowledge_tool(
        mcp_tool
    )

    result = await search_tool.coroutine(
        query="lightweight cotton hoodie",
        runtime=create_runtime(selected_product_id=42),
    )

    assert mcp_tool.received_input == {
        "query": "lightweight cotton hoodie",
    }

    assert isinstance(result, Command)
    assert result.update["selected_product_id"] is None

    message = result.update["messages"][0]

    assert isinstance(message, ToolMessage)
    assert message.content == (
        "Found lightweight cotton hoodie candidates."
    )
