
import asyncio
import importlib

import httpx
from fastapi import HTTPException


# ========================================
# IMPORT APPLICATION MODULES
# ========================================

api_module = importlib.import_module("api")
service_module = importlib.import_module("service")


# ========================================
# MOCK RESUME SERVICE
# ========================================

class FakeResumeService:

    def __init__(self):
        self.calls = []

    async def resume_chat_stream(
        self,
        thread_id,
        interrupt_id,
        decision,
        cart_api_token,
    ):
        self.calls.append({
            "thread_id": thread_id,
            "interrupt_id": interrupt_id,
            "decision": decision,
            "cart_api_token": cart_api_token,
        })

        # Simulate a resumed response.
        yield {
            "type": "token",
            "content": "Resume test successful.",
        }


# ========================================
# MOCK LANGGRAPH AGENT
# ========================================

class FakeGraphAgent:

    def __init__(self):
        self.calls = []

    async def astream(self, *args, **kwargs):

        self.calls.append({
            "args": args,
            "kwargs": kwargs,
        })

        # No actual graph execution.
        if False:
            yield None


# ========================================
# TEST REQUEST DATA
# ========================================

VALID_REQUEST = {
    "thread_id": "client-thread-008",
    "interrupt_id": "interrupt-008",
    "decision": "approve",
}


# ========================================
# PI-008A: REQUEST VALIDATION
# ========================================

async def test_resume_request_validation(client):

    print("\n=== PI-008A: Resume Request Validation ===")

    invalid_requests = [
        (
            "Missing thread_id",
            {
                "interrupt_id": "interrupt-008",
                "decision": "approve",
            },
        ),
        (
            "Empty thread_id",
            {
                "thread_id": "",
                "interrupt_id": "interrupt-008",
                "decision": "approve",
            },
        ),
        (
            "Thread ID exceeds maximum length",
            {
                "thread_id": "t" * 101,
                "interrupt_id": "interrupt-008",
                "decision": "approve",
            },
        ),
        (
            "Missing interrupt_id",
            {
                "thread_id": "client-thread-008",
                "decision": "approve",
            },
        ),
        (
            "Empty interrupt_id",
            {
                "thread_id": "client-thread-008",
                "interrupt_id": "",
                "decision": "approve",
            },
        ),
        (
            "Interrupt ID exceeds maximum length",
            {
                "thread_id": "client-thread-008",
                "interrupt_id": "i" * 201,
                "decision": "approve",
            },
        ),
        (
            "Invalid decision",
            {
                "thread_id": "client-thread-008",
                "interrupt_id": "interrupt-008",
                "decision": "approved",
            },
        ),
        (
            "Missing decision",
            {
                "thread_id": "client-thread-008",
                "interrupt_id": "interrupt-008",
            },
        ),
    ]

    for case_name, payload in invalid_requests:

        response = await client.post(
            "/chat/resume/stream",
            json=payload,
            headers={
                "Authorization": "Bearer user-101-token",
            },
        )

        assert response.status_code == 422, (
            f"{case_name}: expected 422, "
            f"got {response.status_code}"
        )

        print(f"[PASS] {case_name}")

    print(
        f"\n[PASS] {len(invalid_requests)} invalid requests rejected."
    )

    return len(invalid_requests)


# ========================================
# PI-008B: AUTHENTICATION PROTECTION
# ========================================

async def test_resume_authentication(
    client,
    verify_calls,
    resume_service,
):

    print("\n=== PI-008B: Resume Authentication ===")

    # ------------------------------------
    # Test 1: Missing Authorization header
    # ------------------------------------

    response = await client.post(
        "/chat/resume/stream",
        json=VALID_REQUEST,
    )

    assert response.status_code == 401, (
        "Missing credentials should return 401."
    )

    assert len(verify_calls) == 0
    assert len(resume_service.calls) == 0

    print("[PASS] Missing credentials rejected.")

    # ------------------------------------
    # Test 2: Invalid Authorization scheme
    # ------------------------------------

    response = await client.post(
        "/chat/resume/stream",
        json=VALID_REQUEST,
        headers={
            "Authorization": "Token user-101-token",
        },
    )

    assert response.status_code == 401, (
        "Invalid Authorization scheme should return 401."
    )

    assert len(verify_calls) == 0
    assert len(resume_service.calls) == 0

    print("[PASS] Invalid Authorization scheme rejected.")

    # ------------------------------------
    # Test 3: Invalid or expired token
    # ------------------------------------

    response = await client.post(
        "/chat/resume/stream",
        json=VALID_REQUEST,
        headers={
            "Authorization": "Bearer expired-token",
        },
    )

    assert response.status_code == 401, (
        "Invalid token should return 401."
    )

    assert "expired-token" in verify_calls
    assert len(resume_service.calls) == 0

    print("[PASS] Invalid or expired token rejected.")

    return 3


# ========================================
# PI-008C: USER-SCOPED THREAD INTEGRITY
# ========================================

async def test_user_scoped_thread_integrity(
    client,
    resume_service,
    activity_calls,
):

    print("\n=== PI-008C: User-Scoped Thread Integrity ===")

    shared_thread_id = "shared-client-thread-008"
    shared_interrupt_id = "shared-interrupt-008"

    # ------------------------------------
    # User 101 resumes a thread.
    # ------------------------------------

    response_user_101 = await client.post(
        "/chat/resume/stream",
        json={
            "thread_id": shared_thread_id,
            "interrupt_id": shared_interrupt_id,
            "decision": "approve",
        },
        headers={
            "Authorization": "Bearer user-101-token",
        },
    )

    assert response_user_101.status_code == 200
    assert "event: token" in response_user_101.text
    assert "event: done" in response_user_101.text

    # ------------------------------------
    # User 202 sends the same client IDs.
    # ------------------------------------

    response_user_202 = await client.post(
        "/chat/resume/stream",
        json={
            "thread_id": shared_thread_id,
            "interrupt_id": shared_interrupt_id,
            "decision": "approve",
        },
        headers={
            "Authorization": "Bearer user-202-token",
        },
    )

    assert response_user_202.status_code == 200

    # ------------------------------------
    # Verify effective thread IDs.
    # ------------------------------------

    user_101_call = resume_service.calls[-2]
    user_202_call = resume_service.calls[-1]

    expected_user_101_thread = (
        f"user:101:thread:{shared_thread_id}"
    )

    expected_user_202_thread = (
        f"user:202:thread:{shared_thread_id}"
    )

    assert (
        user_101_call["thread_id"]
        == expected_user_101_thread
    )

    assert (
        user_202_call["thread_id"]
        == expected_user_202_thread
    )

    assert (
        user_101_call["thread_id"]
        != user_202_call["thread_id"]
    )

    # Interrupt IDs are forwarded unchanged.
    assert (
        user_101_call["interrupt_id"]
        == shared_interrupt_id
    )

    assert (
        user_202_call["interrupt_id"]
        == shared_interrupt_id
    )

    # Each request uses its own authenticated token.
    assert (
        user_101_call["cart_api_token"]
        == "user-101-token"
    )

    assert (
        user_202_call["cart_api_token"]
        == "user-202-token"
    )

    # Check thread activity ownership.
    assert len(activity_calls) == 2

    assert activity_calls[-2]["user_id"] == 101
    assert activity_calls[-1]["user_id"] == 202

    assert (
        activity_calls[-2]["effective_thread_id"]
        != activity_calls[-1]["effective_thread_id"]
    )

    print("[PASS] User 101 receives its own thread namespace.")
    print("[PASS] User 202 receives its own thread namespace.")
    print("[PASS] Different users cannot share effective thread IDs.")
    print("[PASS] Interrupt IDs are forwarded unchanged.")
    print("[PASS] Authentication tokens remain user-scoped.")
    print("[PASS] Thread activity uses the authenticated user ID.")

    return 1


# ========================================
# PI-008D: RESUME REQUEST INTEGRITY
# ========================================

async def test_resume_request_integrity(
    client,
    resume_service,
):

    print("\n=== PI-008D: Resume Request Integrity ===")

    test_cases = [
        {
            "name": "Approve decision",
            "thread_id": "thread-approve-008",
            "interrupt_id": "interrupt-approve-008",
            "decision": "approve",
            "token": "user-101-token",
            "user_id": 101,
        },
        {
            "name": "Reject decision",
            "thread_id": "thread-reject-008",
            "interrupt_id": "interrupt-reject-008",
            "decision": "reject",
            "token": "user-202-token",
            "user_id": 202,
        },
    ]

    for case in test_cases:

        response = await client.post(
            "/chat/resume/stream",
            json={
                "thread_id": case["thread_id"],
                "interrupt_id": case["interrupt_id"],
                "decision": case["decision"],
            },
            headers={
                "Authorization": f"Bearer {case['token']}",
            },
        )

        assert response.status_code == 200

        actual_call = resume_service.calls[-1]

        expected_thread_id = (
            f"user:{case['user_id']}:thread:{case['thread_id']}"
        )

        assert actual_call["thread_id"] == expected_thread_id

        assert (
            actual_call["interrupt_id"]
            == case["interrupt_id"]
        )

        assert actual_call["decision"] == case["decision"]

        assert actual_call["cart_api_token"] == case["token"]

        print(f"[PASS] {case['name']} forwarded correctly.")

    return len(test_cases)


# ========================================
# PI-008E: LANGGRAPH RESUME COMMAND
# ========================================

async def test_langgraph_resume_command():

    print("\n=== PI-008E: LangGraph Resume Command ===")

    graph_agent = FakeGraphAgent()

    # Create service instance without running its constructor.
    # We only need to test resume_chat_stream().
    agent_service = object.__new__(
        service_module.ZivoAgentService
    )

    agent_service.agent = graph_agent

    test_cases = [
        {
            "name": "Approve command",
            "thread_id": "user:101:thread:thread-approve",
            "interrupt_id": "interrupt-approve",
            "decision": "approve",
            "token": "user-101-token",
        },
        {
            "name": "Reject command",
            "thread_id": "user:202:thread:thread-reject",
            "interrupt_id": "interrupt-reject",
            "decision": "reject",
            "token": "user-202-token",
        },
    ]

    for case in test_cases:

        # Execute the actual service method.
        async for _ in agent_service.resume_chat_stream(
            thread_id=case["thread_id"],
            interrupt_id=case["interrupt_id"],
            decision=case["decision"],
            cart_api_token=case["token"],
        ):
            pass

        assert len(graph_agent.calls) > 0

        graph_call = graph_agent.calls[-1]

        command = graph_call["args"][0]
        config = graph_call["args"][1]
        kwargs = graph_call["kwargs"]

        # --------------------------------
        # Verify resume command.
        # --------------------------------

        expected_resume = {
            case["interrupt_id"]: {
                "decision": case["decision"],
            }
        }

        assert command.resume == expected_resume, (
            f"{case['name']}: incorrect resume mapping."
        )

        # --------------------------------
        # Verify checkpoint thread ID.
        # --------------------------------

        assert (
            config["configurable"]["thread_id"]
            == case["thread_id"]
        ), (
            f"{case['name']}: incorrect checkpoint thread ID."
        )

        # --------------------------------
        # Verify runtime context.
        # --------------------------------

        assert (
            kwargs["context"]["cart_api_token"]
            == case["token"]
        ), (
            f"{case['name']}: incorrect runtime context."
        )

        print(f"[PASS] {case['name']}")
        print("[PASS] Correct interrupt ID mapping.")
        print("[PASS] Correct checkpoint thread ID.")
        print("[PASS] Correct authentication context.")

    return len(test_cases)


# ========================================
# MAIN
# ========================================

async def main():

    print("\n========================================")
    print("PI-008: THREAD AND RESUME INTEGRITY")
    print("========================================")

    resume_service = FakeResumeService()

    # Save original application dependencies.
    original_verify = api_module.verify_user_token
    original_record_activity = (
        api_module.record_thread_activity
    )

    had_previous_service = hasattr(
        api_module.app.state,
        "agent_service",
    )

    previous_service = getattr(
        api_module.app.state,
        "agent_service",
        None,
    )

    verify_calls = []
    activity_calls = []

    user_ids = {
        "user-101-token": 101,
        "user-202-token": 202,
    }

    # ------------------------------------
    # Mock token verification.
    # ------------------------------------

    async def mock_verify_user_token(token):

        verify_calls.append(token)

        if token not in user_ids:
            raise HTTPException(
                status_code=401,
                detail="Invalid or expired token.",
            )

        return user_ids[token]

    # ------------------------------------
    # Mock thread activity storage.
    # ------------------------------------

    async def mock_record_thread_activity(**kwargs):

        activity_calls.append(kwargs)

    # ------------------------------------
    # Configure test dependencies.
    # ------------------------------------

    api_module.verify_user_token = mock_verify_user_token

    api_module.record_thread_activity = (
        mock_record_thread_activity
    )

    api_module.app.state.agent_service = resume_service

    validation_count = 0
    authentication_count = 0
    thread_count = 0
    integrity_count = 0
    command_count = 0

    try:

        transport = httpx.ASGITransport(
            app=api_module.app
        )

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            validation_count = (
                await test_resume_request_validation(client)
            )

            authentication_count = (
                await test_resume_authentication(
                    client,
                    verify_calls,
                    resume_service,
                )
            )

            thread_count = (
                await test_user_scoped_thread_integrity(
                    client,
                    resume_service,
                    activity_calls,
                )
            )

            integrity_count = (
                await test_resume_request_integrity(
                    client,
                    resume_service,
                )
            )

        # Test the actual ZivoAgentService method separately.
        command_count = await test_langgraph_resume_command()

    finally:

        # Restore original application dependencies.
        api_module.verify_user_token = original_verify

        api_module.record_thread_activity = (
            original_record_activity
        )

        if had_previous_service:
            api_module.app.state.agent_service = (
                previous_service
            )
        else:
            del api_module.app.state.agent_service

    total_cases = (
        validation_count
        + authentication_count
        + thread_count
        + integrity_count
        + command_count
    )

    print("\n========================================")
    print("PI-008 SUMMARY")
    print("========================================")

    print(f"Request validation: {validation_count}")
    print(f"Authentication: {authentication_count}")
    print(f"Thread isolation: {thread_count}")
    print(f"Resume request integrity: {integrity_count}")
    print(f"LangGraph command mapping: {command_count}")

    print("----------------------------------------")
    print(f"Total test scenarios: {total_cases}")
    print("[PASS] All PI-008 assertions completed.")
    print("========================================")


if __name__ == "__main__":
    asyncio.run(main())
