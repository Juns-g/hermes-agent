"""Project turns this editor did not submit: the owner's autonomous turns (Paseo's negotiated ACP
lifecycle) and prompts another surface admitted into the attached session."""
from __future__ import annotations

import acp


class GatewayBackgroundMixin:
    def _remember_own_input(self, session_id, input_id):
        """An input this editor submits: its prompt is already on the editor's screen."""
        self._own_inputs[(session_id, input_id)] = None
        if len(self._own_inputs) > 256:
            self._own_inputs.pop(next(iter(self._own_inputs)))

    async def _outside_prompt(self, sid, editor_id, aid, payload):
        """The prompt of a turn another surface (the CLI, TUI, Desktop, a second editor) admitted, as the
        user message that opens it. Its text is the queued row the owner published before the claim; the
        admission id is the message's identity. An automation turn's card is not a typed prompt."""
        if not self._conn or not aid or payload.get('display_kind'):
            return
        row = next((r for r in self._snapshots[sid].get('pending', []) if r.get('admission_id') == aid), None)
        if row is None or not row.get('text') or (sid, row.get('input_id')) in self._own_inputs:
            return
        update = acp.update_user_message_text(row['text'])
        update.message_id = aid
        await self._conn.session_update(session_id=editor_id, update=update)

    async def _background_turn_start(self, sid, editor_id, aid, payload):
        if (not self._background_turns_supported or not self._conn or not aid
                or payload.get('display_kind') != 'internal_notification'):
            return
        key = (sid, aid)
        if key in self._background_turn_ids or key in self._background_turn_done:
            return
        await self._conn.ext_notification('hermes/background_turn', {
            'sessionId': editor_id, 'turnId': aid, 'status': 'started'})
        self._background_turn_ids[key] = editor_id

    async def _background_turn_end(self, sid, aid, payload):
        key = (sid, aid)
        editor_id = self._background_turn_ids.pop(key, None)
        if editor_id is None:
            return
        self._background_turn_done[key] = None
        if len(self._background_turn_done) > 256:
            self._background_turn_done.pop(next(iter(self._background_turn_done)))
        status = payload.get('outcome', 'completed')
        if status not in {'completed', 'failed', 'cancelled'}:
            status = 'failed'
        event = {'sessionId': editor_id, 'turnId': aid, 'status': status}
        if status == 'failed':
            event['error'] = str(payload.get('error') or 'Gateway background continuation failed')
        await self._conn.ext_notification('hermes/background_turn', event)
