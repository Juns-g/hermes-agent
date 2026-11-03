"""A turn another surface admitted into an attached session shows its prompt in the editor, once."""
import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import acp
from acp.schema import UserMessageChunk
import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from tests.waiting import async_wait_until


class Gateway:
    def __init__(self):
        self.events = asyncio.Queue()
        self.rpc = AsyncMock()
        self.seq = 0

    def publish(self, admission_id, kind, payload):
        self.seq += 1
        self.events.put_nowait({"params": {"session_id": "s", "type": kind, "admission_id": admission_id,
                                           "replay_epoch": "e", "seq": self.seq, "payload": payload}})

    def turn(self, admission_id, input_id, text):
        """The owner's frames for one admitted prompt: its queued row, the claim, the reply."""
        self.publish(None, "session.info", {"pending": [
            {"admission_id": admission_id, "input_id": input_id, "text": text, "status": "queued"}]})
        self.publish(admission_id, "message.start", {})
        self.publish(admission_id, "message.delta", {"text": f"reply to {text}"})
        self.publish(admission_id, "message.complete", {"outcome": "completed", "text": f"reply to {text}"})


def editor(conn):
    return [(type(call.kwargs["update"]).__name__, call.kwargs["update"].content.text,
             getattr(call.kwargs["update"], "message_id", None)) for call in conn.session_update.await_args_list]


@asynccontextmanager
async def attached():
    agent = GatewayACPAgent()
    agent._gateway = Gateway()
    agent._conn = AsyncMock()
    agent._snapshots["s"] = {"replay_epoch": "e", "last_sequence": 0}
    agent._event_task = asyncio.create_task(agent._events())
    try:
        yield agent
    finally:
        agent._event_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await agent._event_task


@pytest.mark.asyncio
async def test_a_prompt_typed_on_another_surface_reaches_the_editor_before_its_reply():
    async with attached() as agent:
        agent._gateway.turn("outside", "tui-input", "MARK typed in Hermes")
        await async_wait_until(lambda: "outside" in agent._terminals, timeout=5, what="the outside reply")
    updates = editor(agent._conn)
    users = [u for u in updates if u[0] == UserMessageChunk.__name__]
    assert users == [(UserMessageChunk.__name__, "MARK typed in Hermes", "outside")], updates
    assert updates.index(users[0]) == 0, updates
    assert "".join(text for kind, text, _ in updates if kind != UserMessageChunk.__name__) == "reply to MARK typed in Hermes"


@pytest.mark.asyncio
async def test_the_editors_own_prompt_is_not_echoed_back():
    async with attached() as agent:
        gateway = agent._gateway

        async def submit(method, **params):
            if method == "prompt.submit":  # the owner publishes the admission while the submit is answered
                gateway.turn("own", params["input_id"], "MARK from the editor")
                return {"admission_id": "own"}
            return {}

        gateway.rpc.side_effect = submit
        response = await asyncio.wait_for(agent.prompt([acp.text_block("MARK from the editor")], "s"), 5)
    assert response.stop_reason == "end_turn"
    updates = editor(agent._conn)
    assert [u for u in updates if u[0] == UserMessageChunk.__name__] == [], updates
    assert "".join(text for _, text, _ in updates) == "reply to MARK from the editor"


@pytest.mark.asyncio
@pytest.mark.parametrize("truncated", [False, True])
async def test_resume_preserves_compacted_display_history_with_a_paged_fallback(monkeypatch, truncated):
    from acp_adapter import catalog

    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    messages = [
        {"row_id": 1, "message_uid": "stable-old", "role": "user", "content": "old prompt", "archived": True},
        {"row_id": 2, "role": "assistant", "content": "old reply", "archived": True},
        {"row_id": 5, "role": "user", "content": "carried prompt"},
        {"row_id": 4, "role": "assistant", "content": "model-only merge",
         "display_metadata": {"model_only": True}},
        {"row_id": 6, "role": "assistant", "content": "new canonical reply"},
    ]
    if truncated:
        messages[0]["archived_truncated"] = True
    async def rpc(method, **params):
        if method == 'session.history.page':
            return {'data': json.dumps(messages), 'cursor': None}
        return {'messages': messages, 'replay_epoch': 'e', 'last_sequence': 4}
    gateway = type("Gateway", (), {"rpc": staticmethod(rpc)})()
    agent._client = AsyncMock(return_value=gateway)
    agent._attach_info = AsyncMock(return_value={"cwd": "/synthetic"})
    agent._adopt = AsyncMock()
    agent._notify_unknown = AsyncMock()
    agent._request_live_reasoning = AsyncMock()
    agent._session_fields = AsyncMock(return_value={})
    monkeypatch.setattr(catalog, "logical_session_id", lambda *_: "s")

    await agent._resume("/synthetic", "s", [])
    assert [text for _, text, _ in editor(agent._conn)] == [
        "old prompt", "old reply", "carried prompt", "new canonical reply",
    ]
    assert [mid for _, _, mid in editor(agent._conn)] == ["stable-old", "2", "5", "6"]


@pytest.mark.asyncio
async def test_paged_history_finishes_before_later_live_events(monkeypatch):
    from acp_adapter import catalog

    pulled, release = asyncio.Event(), asyncio.Event()

    class Queue(asyncio.Queue):
        async def get(self):
            frame = await super().get()
            pulled.set()
            return frame

    async with attached() as agent:
        gateway = agent._gateway
        gateway.events = Queue()
        snapshot = {'messages': [{'archived_truncated': True}], 'pending': [],
                    'replay_epoch': 'e', 'last_sequence': 0}

        async def rpc(method, **params):
            if method == 'session.history.page':
                gateway.turn('outside', 'outside-input', 'new external user')
                await release.wait()
                return {'data': json.dumps([{'role': 'user', 'content': 'old user', 'row_id': 1},
                    {'role': 'assistant', 'content': 'old reply', 'row_id': 2}]), 'cursor': None}
            return snapshot

        async def adopt(sid, fresh):
            agent._snapshots[sid] = fresh

        gateway.rpc.side_effect = rpc
        agent._client = AsyncMock(return_value=gateway)
        agent._attach_info = AsyncMock(return_value={'cwd': '/synthetic'})
        agent._adopt = adopt
        agent._notify_unknown = AsyncMock()
        agent._request_live_reasoning = AsyncMock()
        agent._session_fields = AsyncMock(return_value={})
        monkeypatch.setattr(catalog, 'logical_session_id', lambda *_: 's')
        loading = asyncio.create_task(agent._resume('/synthetic', 's', []))
        try:
            await asyncio.wait_for(pulled.wait(), 5)
            assert editor(agent._conn) == []
            release.set()
            await asyncio.wait_for(loading, 5)
            await async_wait_until(lambda: 'outside' in agent._terminals, timeout=5, what='live tail after history')
        finally:
            release.set()
            if not loading.done():
                loading.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await loading
    assert [text for _, text, _ in editor(agent._conn)] == [
        'old user', 'old reply', 'new external user', 'reply to new external user',
    ]
