import pytest

import agents.product_agent as product_agent_module


class FakeMCPTool:

    def __init__(self, name):
        self.name = name

    async def ainvoke(self, arguments):
        return "Mock response"


ALL_CART_TOOLS = {
    "get_cart",
    "add_to_cart",
    "increase_quantity",
    "decrease_quantity",
    "remove_from_cart",
    "clear_cart",
}


EXPECTED_PRODUCT_TOOLS = {
    "search_products",
    "get_product",
    "search_product_knowledge",
    "set_current_product",
    "clear_current_product",
}


def test_product_agent_only_has_product_tools(monkeypatch):

    captured = {}

    # Mock create_agent so no actual LLM is initialized.
    def fake_create_agent(**kwargs):
        captured.update(kwargs)
        return "fake_product_agent"

    monkeypatch.setattr(
        product_agent_module,
        "create_agent",
        fake_create_agent,
    )

    # Simulate MCP providing all available tools.
    mcp_tools = [
        FakeMCPTool(name)
        for name in [
            "search_products",
            "get_product",
            "search_product_knowledge",
            "get_cart",
            "add_to_cart",
            "increase_quantity",
            "decrease_quantity",
            "remove_from_cart",
            "clear_cart",
        ]
    ]

    product_agent_module.create_product_agent(
        model=object(),
        mcp_tools=mcp_tools,
    )

    registered_tools = {
        tool.name
        for tool in captured["tools"]
    }

    # Verify expected product tools.
    assert registered_tools == EXPECTED_PRODUCT_TOOLS

    # Verify no cart tools are accessible.
    assert registered_tools.isdisjoint(ALL_CART_TOOLS)