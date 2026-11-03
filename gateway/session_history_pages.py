"""Read-only, connection-owned JSON fragments of one canonical display-history snapshot."""
import asyncio
from dataclasses import dataclass
import json
from collections.abc import Iterator
import uuid

from gateway.session_busy_controls import authorize
from gateway.session_contract import SessionRef
from hermes_state_runtime import RuntimeStoreError

# ASCII JSON fragments are escaped once more by JSON-RPC: even a single huge multibyte row
# stays below 128 KiB plus the envelope, without changing either transport's frame limits.
HISTORY_PAGE_CHARS = 64 * 1024


@dataclass
class HistoryRead:
    ref: SessionRef
    version: tuple
    cut: tuple
    cursor: str
    chunks: Iterator[str]
    pending: str


def _chunks(history):
    pending = ''
    for token in json.JSONEncoder(ensure_ascii=True, separators=(',', ':')).iterencode(history):
        pending += token
        while len(pending) >= HISTORY_PAGE_CHARS:
            yield pending[:HISTORY_PAGE_CHARS]
            pending = pending[HISTORY_PAGE_CHARS:]
    if pending:
        yield pending


def _version(authority, ref):
    from gateway.session_local_recovery import transcript_target
    live = authority.sessions[ref.session_id]
    with live.event_stream.lock:
        target = transcript_target(authority, ref)
        return (target, authority.db.conversation_revision(target, include_ancestors=True),
                live.event_stream.watermark())


def _read_display(authority, ref, target):
    from gateway.session_local_recovery import local_history
    db = authority.db
    live = db.get_messages_as_conversation(target, include_row_ids=True)
    display = db.get_messages_as_conversation(
        target, include_ancestors=True, include_compacted=True, include_row_ids=True)
    # Feed the existing display/lineage projection an uncapped prepared read. A concurrent
    # rewrite is rejected by the version fence before any fragment becomes visible.
    return local_history(authority, ref, (target, ({m['_row_id'] for m in live}, display, False)))


async def history_page(connection, ref, params):
    authorize(connection, ref, params, 'session:read')
    epoch, sequence, cursor = params['replay_epoch'], params['last_sequence'], params.get('cursor')
    if (not isinstance(epoch, str) or type(sequence) is not int or sequence < 0
            or (cursor is not None and (not isinstance(cursor, str) or not cursor))):
        raise RuntimeStoreError('invalid_params')
    cut = (epoch, sequence)
    version = _version(connection.authority, ref)
    if cursor is None:
        connection.history_read = None
        if version[2] != cut:
            raise RuntimeStoreError('history_changed')
        history = await asyncio.to_thread(_read_display, connection.authority, ref, version[0])
        authorize(connection, ref, params, 'session:read')
        if _version(connection.authority, ref) != version:
            raise RuntimeStoreError('history_changed')
        chunks = _chunks(history)
        state = HistoryRead(ref, version, cut, uuid.uuid4().hex, chunks, next(chunks))
    else:
        state = connection.history_read
        if state is None or (state.ref, state.cut, state.cursor) != (ref, cut, cursor):
            raise RuntimeStoreError('invalid_params')
        if version[:2] != state.version[:2] or version[2][0] != state.cut[0]:
            connection.history_read = None
            raise RuntimeStoreError('history_changed')
    data, following = state.pending, next(state.chunks, None)
    if following is None:
        connection.history_read = None
        return {'data': data, 'cursor': None}
    state.pending, state.cursor = following, uuid.uuid4().hex
    connection.history_read = state
    return {'data': data, 'cursor': state.cursor}
