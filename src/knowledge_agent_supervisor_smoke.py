"""Read-only integration smoke test for Supervisor -> Knowledge Agent.

Run from the project's src/ directory:
    py knowledge_agent_supervisor_smoke.py

Required .env value:
    LANGGRAPH_DB_URI

This test uses the real Supervisor, Knowledge Agent, Gemini model, and MCP
policy retrieval tool. It only searches policy knowledge and does not modify
application data.
"""

from __future__ import annotations

import asyncio
import json
import os
import selectors
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

load_dotenv()

import agent as agent_module
from schemas.knowledge import KnowledgeAgentResponse


POLICY_QUESTION = (
    "Apa kebijakan pengembalian produk di Zivo? "
    "Jelaskan persyaratan dan batas waktu pengembalian "
    "sesuai informasi yang tercantum dalam dokumen kebijakan."
)


class ObservedKnowledgeAgent:
    """Pass through the real worker while capturing its result."""

    def __init__(self, knowledge_agent, capture: dict):
        self.knowledge_agent = knowledge_agent
        self.capture = capture

    async def ainvoke(self, *args, **kwargs):
        result = await self.knowledge_agent.ainvoke(*args, **kwargs)
        self.capture["worker_result"] = result
        self.capture["structured_response"] = result.get("structured_response")
        return result


def extract_text(content: object) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(getattr(item, "text", None), str):
                parts.append(item.text)
        return "\n".join(parts)

    return ""


def get_tool_calls(messages: list) -> list[dict]:
    calls: list[dict] = []

    for message in messages:
        for call in getattr(message, "tool_calls", []):
            if isinstance(call, dict):
                calls.append(call)

    return calls


def parse_json_object(content: object) -> dict | None:
    text = extract_text(content)
    if not text:
        return None

    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None

    return payload if isinstance(payload, dict) else None


async def main() -> None:
    db_uri = os.getenv("LANGGRAPH_DB_URI")
    if not db_uri:
        raise RuntimeError("LANGGRAPH_DB_URI is missing from .env.")

    server_path = Path(__file__).resolve().with_name("mcp_server.py")
    if not server_path.exists():
        raise FileNotFoundError(f"MCP server file was not found: {server_path}")

    thread_id = f"knowledge-handoff-smoke-{uuid4().hex}"
    config = {"configurable": {"thread_id": thread_id}}
    capture: dict = {}

    # Observe the actual Knowledge Agent result without replacing the agent.
    original_create_knowledge_agent_tool = (
        agent_module.create_knowledge_agent_tool
    )

    def create_observed_knowledge_agent_tool(knowledge_agent):
        observed_agent = ObservedKnowledgeAgent(knowledge_agent, capture)
        return original_create_knowledge_agent_tool(observed_agent)

    agent_module.create_knowledge_agent_tool = (
        create_observed_knowledge_agent_tool
    )

    try:
        print("Connecting to PostgreSQL checkpointer and MCP server...")

        async with AsyncPostgresSaver.from_conn_string(db_uri) as checkpointer:
            await checkpointer.setup()

            async with MCPAdapter(server_path) as adapter:
                mcp_tools = await adapter.list_tools()
                available_tools = {tool.name for tool in mcp_tools}

                print(f"MCP tools loaded: {len(mcp_tools)}")

                if "search_policy_knowledge" not in available_tools:
                    raise RuntimeError(
                        "MCP server does not expose search_policy_knowledge."
                    )

                supervisor = agent_module.create_zivo_agent(
                    checkpointer,
                    mcp_tools,
                )

                print("Supervisor initialized.")
                print(f"\nQuestion: {POLICY_QUESTION}")

                result = await supervisor.ainvoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": POLICY_QUESTION,
                            }
                        ],
                        "selected_product_id": None,
                    },
                    config,
                    context={"cart_api_token": None},
                )

        supervisor_messages = result.get("messages", [])
        if not supervisor_messages:
            raise AssertionError("Supervisor returned no messages.")

        # 1. Confirm Supervisor delegated to Knowledge Agent.
        supervisor_calls = get_tool_calls(supervisor_messages)
        supervisor_call_names = [call.get("name") for call in supervisor_calls]

        print("\n=== SUPERVISOR ROUTING ===")
        print(supervisor_call_names)

        if "knowledge_agent" not in supervisor_call_names:
            raise AssertionError(
                "Supervisor did not delegate to knowledge_agent. "
                f"Actual tool calls: {supervisor_call_names}"
            )

        # 2. Confirm the worker returned a Pydantic structured response.
        response = capture.get("structured_response")
        if not isinstance(response, KnowledgeAgentResponse):
            raise AssertionError(
                "Knowledge Agent did not return KnowledgeAgentResponse. "
                f"Received: {type(response).__name__}"
            )

        worker_result = capture.get("worker_result") or {}
        worker_messages = worker_result.get("messages", [])
        worker_calls = get_tool_calls(worker_messages)
        worker_call_names = [call.get("name") for call in worker_calls]

        print("\n=== KNOWLEDGE AGENT TOOL CALLS ===")
        print(worker_call_names)

        if "search_policy_knowledge" not in worker_call_names:
            raise AssertionError(
                "Knowledge Agent did not call search_policy_knowledge. "
                f"Actual tool calls: {worker_call_names}"
            )

        if response.status not in {
            "answered",
            "partially_answered",
            "not_found",
        }:
            raise AssertionError(
                f"Unexpected Knowledge Agent status: {response.status!r}"
            )

        if not response.answer.strip():
            raise AssertionError("Knowledge Agent returned an empty answer.")

        # 3. Find the exact ToolMessage sent from the wrapper to Supervisor.
        knowledge_call_ids = {
            call.get("id")
            for call in supervisor_calls
            if call.get("name") == "knowledge_agent" and call.get("id")
        }

        supervisor_knowledge_message = next(
            (
                message
                for message in supervisor_messages
                if isinstance(message, ToolMessage)
                and message.tool_call_id in knowledge_call_ids
            ),
            None,
        )

        if supervisor_knowledge_message is None:
            raise AssertionError(
                "Could not find the Knowledge Agent ToolMessage "
                "received by Supervisor."
            )

        supervisor_payload = parse_json_object(
            supervisor_knowledge_message.content
        )
        if supervisor_payload is None:
            raise AssertionError(
                "Knowledge Agent wrapper did not send valid JSON to Supervisor. "
                f"Received: {extract_text(supervisor_knowledge_message.content)!r}"
            )

        expected_payload = response.model_dump(mode="json")
        if supervisor_payload != expected_payload:
            raise AssertionError(
                "Structured response sent to Supervisor does not match the "
                "Knowledge Agent response.\n"
                f"Expected: {json.dumps(expected_payload, ensure_ascii=False)}\n"
                f"Actual: {json.dumps(supervisor_payload, ensure_ascii=False)}"
            )

        # 4. Display the worker result and the exact JSON seen by Supervisor.
        print("\n=== KNOWLEDGE AGENT STRUCTURED RESPONSE ===")
        print(response.model_dump_json(indent=2))

        print("\n=== STRUCTURED JSON RECEIVED BY SUPERVISOR ===")
        print(json.dumps(supervisor_payload, ensure_ascii=False, indent=2))

        final_response = extract_text(supervisor_messages[-1].content)
        print("\n=== SUPERVISOR FINAL RESPONSE ===")
        print(final_response or "<No final text response>")

        print("\nSUPERVISOR -> KNOWLEDGE AGENT STRUCTURED HANDOFF: PASSED")
        print("Thread ID:", thread_id)

    finally:
        agent_module.create_knowledge_agent_tool = (
            original_create_knowledge_agent_tool
        )


if __name__ == "__main__":
    # Use SelectorEventLoop for compatibility with async PostgreSQL on Windows.
    asyncio.run(
        main(),
        loop_factory=lambda: asyncio.SelectorEventLoop(
            selectors.SelectSelector()
        ),
    )
