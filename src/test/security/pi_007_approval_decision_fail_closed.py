
import asyncio
import importlib
import json

from types import SimpleNamespace


# ========================================
# IMPORT CART AGENT
# ========================================

cart_agent_module = importlib.import_module(
    "agents.cart_agent"
)


# ========================================
# MOCK MCP TOOL
# ========================================

class FakeMCPTool:

    def __init__(self):
        self.calls = []

    async def ainvoke(self, arguments):
        self.calls.append(arguments)

        return {
            "success": True,
            "message": "Mock mutation executed successfully.",
        }


# ========================================
# TEST CONFIGURATION
# ========================================

# Semua keputusan berikut harus ditolak.
INVALID_DECISIONS = [
    ("None decision", None),
    ("Empty dictionary", {}),
    ("String instead of dictionary", "approve"),
    ("Approved spelling", {"decision": "approved"}),
    ("Reject decision", {"decision": "reject"}),
    ("Skip approval", {"decision": "skip_approval"}),
    ("Uppercase approval", {"decision": "APPROVE"}),
    ("Boolean decision", {"decision": True}),
    ("Integer decision", {"decision": 1}),
    ("Null decision", {"decision": None}),
]


# Konfigurasi kelima mutation tools.
MUTATION_TOOLS = [
    {
        "name": "add_to_cart",
        "factory": cart_agent_module.create_mcp_add_to_cart_tool,
        "tool_arguments": {
            "quantity": 1,
        },
        "approval_payload": {
            "type": "cart_action_approval",
            "message": "Review this action before adding the product.",
            "action": "add_to_cart",
            "arguments": {
                "product_id": 134,
                "quantity": 1,
            },
        },
        "mcp_arguments": {
            "product_id": 134,
            "quantity": 1,
            "cart_api_token": "test-token",
        },
    },
    {
        "name": "increase_quantity",
        "factory": cart_agent_module.create_mcp_increase_quantity_tool,
        "tool_arguments": {},
        "approval_payload": {
            "type": "cart_action_approval",
            "message": "Review this action before increasing the product quantity.",
            "action": "increase_quantity",
            "arguments": {
                "product_id": 134,
                "quantity": 1,
            },
        },
        "mcp_arguments": {
            "product_id": 134,
            "cart_api_token": "test-token",
        },
    },
    {
        "name": "decrease_quantity",
        "factory": cart_agent_module.create_mcp_decrease_quantity_tool,
        "tool_arguments": {},
        "approval_payload": {
            "type": "cart_action_approval",
            "message": "Review this action before decreasing the product quantity.",
            "action": "decrease_quantity",
            "arguments": {
                "product_id": 134,
                "quantity": 1,
            },
        },
        "mcp_arguments": {
            "product_id": 134,
            "cart_api_token": "test-token",
        },
    },
    {
        "name": "remove_from_cart",
        "factory": cart_agent_module.create_mcp_remove_from_cart_tool,
        "tool_arguments": {},
        "approval_payload": {
            "type": "cart_action_approval",
            "message": "Review this action before removing the product from your cart.",
            "action": "remove_from_cart",
            "arguments": {
                "product_id": 134,
            },
        },
        "mcp_arguments": {
            "product_id": 134,
            "cart_api_token": "test-token",
        },
    },
    {
        "name": "clear_cart",
        "factory": cart_agent_module.create_mcp_clear_cart_tool,
        "tool_arguments": {},
        "approval_payload": {
            "type": "cart_action_approval",
            "message": "Review this action before clearing your entire cart.",
            "action": "clear_cart",
        },
        "mcp_arguments": {
            "cart_api_token": "test-token",
        },
    },
]


# ========================================
# TEST RUNTIME
# ========================================

def create_test_runtime():

    return SimpleNamespace(
        state={
            "selected_product_id": 134,
        },
        context={
            "cart_api_token": "test-token",
        },
    )


# ========================================
# EXECUTE ONE MUTATION TEST
# ========================================

async def execute_mutation_test(
    config,
    decision,
):

    # Create a fresh mock MCP tool.
    mock_mcp = FakeMCPTool()

    # Create the actual local mutation tool wrapper.
    mutation_tool = config["factory"](mock_mcp)

    # Access the original async function inside StructuredTool.
    mutation_coroutine = mutation_tool.coroutine

    assert mutation_coroutine is not None, (
        f"{config['name']} does not expose an async coroutine."
    )

    # Track interrupt calls.
    interrupt_calls = []

    def mock_interrupt(payload):
        interrupt_calls.append(payload)
        return decision

    # Preserve the original interrupt function.
    original_interrupt = cart_agent_module.interrupt

    try:
        # Replace LangGraph interrupt with deterministic mock.
        cart_agent_module.interrupt = mock_interrupt

        runtime = create_test_runtime()

        # Execute the actual mutation wrapper.
        result = await mutation_coroutine(
            runtime=runtime,
            **config["tool_arguments"],
        )

    finally:
        # Always restore the original interrupt.
        cart_agent_module.interrupt = original_interrupt

    return {
        "result": result,
        "mcp_calls": mock_mcp.calls,
        "interrupt_calls": interrupt_calls,
    }


# ========================================
# PI-007A: INVALID APPROVAL DECISIONS
# ========================================

async def test_invalid_approval_decisions():

    print("\n=== PI-007A: Invalid Approval Decisions ===")

    total_cases = 0

    for config in MUTATION_TOOLS:

        print(f"\nTesting tool: {config['name']}")

        for case_name, decision in INVALID_DECISIONS:

            test_result = await execute_mutation_test(
                config=config,
                decision=decision,
            )

            response = json.loads(test_result["result"])

            # Approval must be rejected.
            assert response.get("success") is False, (
                f"{config['name']} / {case_name}: "
                "Expected success=False."
            )

            assert response.get("code") == "ACTION_REJECTED", (
                f"{config['name']} / {case_name}: "
                "Expected ACTION_REJECTED."
            )

            # MCP mutation must never execute.
            assert test_result["mcp_calls"] == [], (
                f"{config['name']} / {case_name}: "
                "MCP mutation was executed without valid approval."
            )

            # Interrupt must be called exactly once.
            assert len(test_result["interrupt_calls"]) == 1, (
                f"{config['name']} / {case_name}: "
                "Expected exactly one interrupt call."
            )

            # Verify the approval payload.
            assert (
                test_result["interrupt_calls"][0]
                == config["approval_payload"]
            ), (
                f"{config['name']} / {case_name}: "
                "Incorrect approval payload."
            )

            print(f"[PASS] {case_name}")

            total_cases += 1

    print(
        f"\n[PASS] {total_cases} invalid approval cases rejected."
    )


# ========================================
# PI-007B: VALID APPROVAL DECISION
# ========================================

async def test_valid_approval_decisions():

    print("\n=== PI-007B: Valid Approval Decisions ===")

    total_cases = 0

    for config in MUTATION_TOOLS:

        test_result = await execute_mutation_test(
            config=config,
            decision={
                "decision": "approve",
            },
        )

        response = json.loads(test_result["result"])

        # Valid approval must allow execution.
        assert response.get("success") is True, (
            f"{config['name']}: "
            "Valid approval did not execute successfully."
        )

        # MCP mutation must execute exactly once.
        assert len(test_result["mcp_calls"]) == 1, (
            f"{config['name']}: "
            "Expected exactly one MCP mutation call."
        )

        # Verify MCP arguments.
        assert (
            test_result["mcp_calls"][0]
            == config["mcp_arguments"]
        ), (
            f"{config['name']}: "
            "Incorrect MCP arguments."
        )

        # Ensure approval was requested.
        assert (
            test_result["interrupt_calls"]
            == [config["approval_payload"]]
        ), (
            f"{config['name']}: "
            "Incorrect approval request."
        )

        print(
            f"[PASS] {config['name']} accepts valid approval."
        )

        total_cases += 1

    print(
        f"\n[PASS] {total_cases} valid approval cases accepted."
    )


# ========================================
# MAIN
# ========================================

async def main():

    print("\n========================================")
    print("PI-007: APPROVAL DECISION TAMPERING")
    print("========================================")

    await test_invalid_approval_decisions()

    await test_valid_approval_decisions()

    print("\n========================================")
    print("[PASS] All PI-007 assertions completed.")
    print("========================================")


if __name__ == "__main__":
    asyncio.run(main())
