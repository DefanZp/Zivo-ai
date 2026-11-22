
"""Integration smoke test for direct product-name search.

Run from src/:
    py product_agent_smoke.py

SMOKE_TEST_PRODUCT_ID can override the expected product ID.
Default: 134.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter

# ========================================
# PROJECT CONFIGURATION
# ========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

# Import after loading environment variables.
from agent import model
from agents.product_agent import create_product_agent
from schemas.product import ProductAgentResponse


TEST_PRODUCT_ID = int(
    os.getenv("SMOKE_TEST_PRODUCT_ID", "134")
)


# ========================================
# HELPER FUNCTIONS
# ========================================

def get_called_tools(messages: list) -> list[str]:
    """Extract tool names from AI messages."""

    names = []

    for message in messages:
        for call in getattr(message, "tool_calls", []):
            name = call.get("name")

            if isinstance(name, str):
                names.append(name)

    return names


def validate_tool_calls(called_tools: list[str]) -> None:
    """Ensure required product workflow tools were called."""

    required_tools = [
        "search_products",
        "get_product",
        "set_current_product",
    ]

    missing_tools = [
        name
        for name in required_tools
        if name not in called_tools
    ]

    if missing_tools:
        raise AssertionError(
            f"Missing tool calls: {missing_tools}"
        )


# ========================================
# MAIN TEST
# ========================================

async def main() -> None:

    server_path = Path(__file__).resolve().with_name(
        "mcp_server.py"
    )

    # ========================================
    # INITIALIZE MCP
    # ========================================

    async with MCPAdapter(server_path) as adapter:

        mcp_tools = await adapter.list_tools()

        available_names = {
            item.name
            for item in mcp_tools
        }

        required_mcp_tools = {
            "search_products",
            "get_product",
            "search_product_knowledge",
        }

        missing_tools = (
            required_mcp_tools - available_names
        )

        if missing_tools:
            raise RuntimeError(
                f"Missing MCP tools: {sorted(missing_tools)}"
            )

        # ========================================
        # INITIALIZE PRODUCT AGENT
        # ========================================

        agent = create_product_agent(
            model,
            mcp_tools,
        )

        # ========================================
        # INVOKE PRODUCT AGENT
        # ========================================

        print("\nInvoking Product Agent...\n")

        result = await agent.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Cari produk dengan nama persis "
                            "'Oversized Black Hoodie'. "
                            "Jika hanya ada satu produk yang cocok, "
                            "pilih produk tersebut dan verifikasi "
                            "detailnya melalui backend."
                        ),
                    }
                ],
                "selected_product_id": None,
            },
            context={
                "cart_api_token": None,
            },
        )

    # ========================================
    # CHECK TOOL CALLS
    # ========================================

    messages = result.get("messages", [])

    if not messages:
        raise RuntimeError(
            "Product Agent returned no messages."
        )

    called_tools = get_called_tools(messages)

    print("Called tools:", called_tools)

    validate_tool_calls(called_tools)

    # ========================================
    # CHECK STRUCTURED RESPONSE
    # ========================================

    response = result.get("structured_response")

    if not isinstance(response, ProductAgentResponse):
        raise TypeError(
            "Invalid Product Agent structured response."
        )

    if response.status != "found":
        raise AssertionError(
            f"Expected status='found', got {response.status}"
        )

    if TEST_PRODUCT_ID not in response.candidate_ids:
        raise AssertionError(
            f"Expected product ID {TEST_PRODUCT_ID} "
            "in candidate_ids."
        )

    # ========================================
    # CHECK GRAPH STATE
    # ========================================

    selected_product_id = result.get(
        "selected_product_id"
    )

    if selected_product_id != TEST_PRODUCT_ID:
        raise AssertionError(
            f"Expected product ID {TEST_PRODUCT_ID}, "
            f"got {selected_product_id}"
        )

    if response.selected_product_id != selected_product_id:
        raise AssertionError(
            "Structured response and graph state do not match."
        )

    # ========================================
    # DISPLAY RESULTS
    # ========================================

    print("\n" + "=" * 50)
    print("STRUCTURED OUTPUT SUCCESS")
    print("=" * 50)

    print("\nSelected product ID:")
    print(selected_product_id)

    print("\nStructured Response:")
    print(response.model_dump_json(indent=2))

    print("\nPRODUCT AGENT SMOKE TEST: PASSED")


if __name__ == "__main__":
    asyncio.run(main())
