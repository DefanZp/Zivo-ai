
"""Integration smoke test for Product Agent to Supervisor handoff.

Run from src/:
    py supervisor_product_handoff_smoke.py

This test:
1. Initializes the real Zivo Supervisor.
2. Delegates a product request to Product Agent.
3. Checks the structured response passed through its wrapper.
4. Verifies selected_product_id reaches Supervisor state.

No cart mutation and no PostgreSQL checkpoint are used.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from langchain_core.messages import ToolMessage

# ========================================
# PROJECT CONFIGURATION
# ========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

# Import after loading environment variables.
from agent import create_zivo_agent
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


def extract_text(content: object) -> str:
    """Normalize message content into text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict):
                text = item.get("text")

                if isinstance(text, str):
                    parts.append(text)

            elif isinstance(getattr(item, "text", None), str):
                parts.append(item.text)

        return "\n".join(parts)

    return ""


def get_product_response(messages: list) -> ProductAgentResponse:
    """Extract and validate Product Agent response from wrapper."""

    for message in messages:

        if not isinstance(message, ToolMessage):
            continue

        content = extract_text(message.content)

        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            continue

        if not isinstance(payload, dict):
            continue

        if "candidate_ids" not in payload:
            continue

        return ProductAgentResponse.model_validate(payload)

    raise RuntimeError(
        "ProductAgentResponse was not found in Supervisor messages."
    )


def get_final_response(messages: list) -> str:
    """Get Supervisor's final natural language response."""

    for message in reversed(messages):

        if message.type != "ai":
            continue

        if getattr(message, "tool_calls", []):
            continue

        content = extract_text(message.content)

        if content.strip():
            return content

    raise RuntimeError(
        "Supervisor returned an empty final response."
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

    print("\nInitializing MCP server...")

    async with MCPAdapter(server_path) as adapter:

        mcp_tools = await adapter.list_tools()

        print(
            f"Discovered {len(mcp_tools)} MCP tools."
        )

        # ========================================
        # INITIALIZE SUPERVISOR
        # ========================================

        print("\nInitializing Zivo Supervisor...")

        supervisor = create_zivo_agent(
            checkpointer=None,
            mcp_tools=mcp_tools,
        )

        print("Supervisor initialized successfully.")

        # ========================================
        # INVOKE SUPERVISOR
        # ========================================

        user_message = (
            "Cari produk dengan nama persis "
            "'Oversized Black Hoodie'. "
            "Jika ditemukan satu produk yang cocok, "
            "pilih produk tersebut dan verifikasi "
            "detailnya melalui backend."
        )

        print("\nUser:", user_message)

        print("\nInvoking Supervisor...\n")

        result = await supervisor.ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": user_message,
                    }
                ],
                "selected_product_id": None,
            },
            context={
                "cart_api_token": None,
            },
        )

    # ========================================
    # CHECK SUPERVISOR ROUTING
    # ========================================

    messages = result.get("messages", [])

    if not messages:
        raise RuntimeError(
            "Supervisor returned no messages."
        )

    called_agents = get_called_tools(messages)

    print("\nSupervisor called agents:")
    print(called_agents)

    if "product_agent" not in called_agents:
        raise AssertionError(
            "Supervisor did not delegate to Product Agent."
        )

    # ========================================
    # CHECK STRUCTURED RESPONSE HANDOFF
    # ========================================

    response = get_product_response(messages)

    if response.status != "found":
        raise AssertionError(
            f"Expected status='found', got {response.status}"
        )

    if TEST_PRODUCT_ID not in response.candidate_ids:
        raise AssertionError(
            f"Product ID {TEST_PRODUCT_ID} "
            "was not included in candidate_ids."
        )

    print("\nProduct Agent structured response:")
    print(response.model_dump_json(indent=2))

    # ========================================
    # CHECK SUPERVISOR GRAPH STATE
    # ========================================

    selected_product_id = result.get(
        "selected_product_id"
    )

    if selected_product_id != TEST_PRODUCT_ID:
        raise AssertionError(
            f"Expected selected_product_id={TEST_PRODUCT_ID}, "
            f"got {selected_product_id}."
        )

    if response.selected_product_id != selected_product_id:
        raise AssertionError(
            "Structured response and Supervisor state do not match."
        )

    print("\nSelected product ID:", selected_product_id)

    # ========================================
    # CHECK SUPERVISOR FINAL RESPONSE
    # ========================================

    final_response = get_final_response(messages)

    print("\nSupervisor final response:")
    print(final_response)

    # ========================================
    # FINAL RESULT
    # ========================================

    print("\n" + "=" * 50)
    print("SUPERVISOR PRODUCT HANDOFF: PASSED")
    print("=" * 50)


# ========================================
# ENTRY POINT
# ========================================

if __name__ == "__main__":
    asyncio.run(main())
