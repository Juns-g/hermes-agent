"""Canonical display replay crosses the resume budget without oversized WS frames or history writes."""
import json

import pytest

from tests.gateway.test_session_mutation_model_busy import _owner


def _expected(db, target):
    from gateway.session_local_recovery import _merge_live_in_stored_order
    display = db.get_messages_as_conversation(target, include_compacted=True, include_ancestors=True, include_row_ids=True)
    live = db.get_messages_as_conversation(target, include_row_ids=True)
    return [{**{k: v for k, v in row.items() if k != '_row_id'}, 'row_id': row['_row_id']}
            for row in _merge_live_in_stored_order(display, live)]


@pytest.mark.asyncio
async def test_display_pages_cross_the_real_resume_budget_and_split_a_multibyte_row(tmp_path, monkeypatch):
    from gateway.session_local_recovery import display_rows, transcript_target, RESUME_HISTORY_BYTES

    async def handle(event):
        raise AssertionError('history must not execute a turn')
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    try:
        target = transcript_target(authority, ref)
        for i in range(28):
            db.append_message(target, 'user', f'old question {i}')
            db.append_message(target, 'assistant', f'old answer {i}:' + 'x' * 130_000)
        db.append_message(target, 'assistant', '\u6c49\u5b57\U0001f642' * 24_000)
        db.archive_and_compact(target, [{'role': 'user', 'content': 'active summary'}])
        db.append_message(target, 'user', 'new external question')
        db.append_message(target, 'assistant', 'new external reply')
        expected = _expected(db, target)
        assert len(json.dumps(expected).encode()) > RESUME_HISTORY_BYTES
        assert display_rows(db, target)[2] is True
        before = db.get_messages(target, include_inactive=True)
        epoch, sequence = authority.sessions[ref.session_id].event_stream.watermark()
        chunks, frame_bytes, cursor = [], [], None
        while True:
            reply = await owner.dispatch({'id': 1, 'method': 'session.history.page', 'params': {
                'session_id': ref.session_id, 'replay_epoch': epoch, 'last_sequence': sequence, 'cursor': cursor}})
            assert 'result' in reply, reply
            page = reply['result']
            chunks.append(page['data'])
            frame_bytes.append(len(json.dumps(reply).encode()))
            cursor = page['cursor']
            if cursor is None:
                break
        assert json.loads(''.join(chunks)) == expected
        assert len(chunks) > 1 and max(frame_bytes) < 256 * 1024
        assert max(len(json.dumps(row).encode()) for row in expected) > max(frame_bytes)
        assert db.get_messages(target, include_inactive=True) == before
    finally:
        await owner.close()
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_display_cursor_stays_owned_and_rejects_a_changed_compression_lineage(tmp_path, monkeypatch):
    from gateway.session_controls import AuthorityConnection
    from gateway.session_local_recovery import transcript_target
    from tests.gateway.test_local_resume_compression_child import _compressed

    compressed = await _compressed(tmp_path, monkeypatch)
    authority = compressed.warm
    identity = {'provider': 'local', 'user_id': 'owner', 'profile_id': 'fixture',
                'instance_id': authority.instance_id, 'capabilities': ['session:read', 'session:create']}
    owner = AuthorityConnection(authority, object(), identity)
    intruder = AuthorityConnection(authority, object(), {**identity, 'user_id': 'intruder'})
    try:
        resumed = await owner.dispatch({'id': 1, 'method': 'session.resume', 'params': {'session_id': 'child-1'}})
        assert 'result' in resumed, resumed
        snapshot = resumed['result']
        assert snapshot['session_id'] == compressed.owner
        from gateway.session_contract import SessionRef
        ref = SessionRef('fixture', compressed.owner)
        target = transcript_target(authority, ref)
        authority.db.append_message(target, 'assistant', 'x' * 150_000)
        epoch, seq = authority.sessions[ref.session_id].event_stream.watermark()
        params = {'session_id': ref.session_id, 'replay_epoch': epoch, 'last_sequence': seq}
        first = await owner.dispatch({'id': 2, 'method': 'session.history.page', 'params': params})
        assert 'result' in first, first
        cursor = first['result']['cursor']
        assert cursor is not None
        denied = await intruder.dispatch({'id': 3, 'method': 'session.history.page', 'params': {**params, 'cursor': cursor}})
        assert denied['error']['message'] == 'permission_denied', denied
        profile = await owner.dispatch({'id': 3, 'method': 'session.history.page', 'params': {**params, 'cursor': cursor, 'profile': 'foreign'}})
        assert profile['error']['message'] == 'profile_mismatch', profile
        authority.db.append_message(target, 'user', 'changed while paging')
        stale = await owner.dispatch({'id': 4, 'method': 'session.history.page', 'params': {**params, 'cursor': cursor}})
        assert stale['error']['message'] == 'history_changed', stale
    finally:
        await owner.close()
        await intruder.close()
        compressed.warm.runner.session_store.close_all_db_handles()
