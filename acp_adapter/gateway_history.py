"""Complete a truncated resume using the canonical owner's bounded display read."""
import json

from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError


async def complete_history(client, session_id, snapshot, resume_params):
    # A turn can commit between resume and the read, or while pages are in flight. Discard
    # that incomplete attempt before projecting anything, then take a fresh fenced snapshot.
    for _ in range(3):
        chunks, cursor = [], None
        try:
            while True:
                page = await client.rpc('session.history.page', session_id=session_id,
                    replay_epoch=snapshot['replay_epoch'], last_sequence=snapshot['last_sequence'], cursor=cursor)
                chunks.append(page['data'])
                cursor = page['cursor']
                if cursor is None:
                    return {**snapshot, 'messages': json.loads(''.join(chunks))}
        except GatewayRPCError as exc:
            if str(exc) != 'history_changed':
                raise
            snapshot = await client.rpc('session.resume', session_id=session_id, **resume_params)
    raise GatewayClientError('history_changed: transcript changed during three display reads; retained history was not replaced')
