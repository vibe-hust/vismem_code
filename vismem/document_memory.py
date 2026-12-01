"""Two disk-backed agent documents: current state and incremental visual history."""
from copy import deepcopy
import json
from pathlib import Path
import re
from .state_updates import MARKER, state_page


def replace_text(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


class DocumentMemory:
    def __init__(self, root, max_chars=16000):
        self.root = Path(root)
        self.max_chars = max_chars
        self.state_path = self.root/'STATE.md'
        self.timeline_path = self.root/'TIMELINE.md'
        self.pending_path = self.root/'document-pending.json'
        self.recover()
        if not self.state_path.exists():
            replace_text(self.state_path, '# Current state\nNo generated observations yet.\n')
        if not self.timeline_path.exists():
            replace_text(self.timeline_path, '# Key-event timeline\n')

    def recover(self):
        # Complete an interrupted two-file write without another model call.
        if self.pending_path.exists():
            pending = json.loads(self.pending_path.read_text())
            replace_text(self.state_path, pending['state'])
            replace_text(self.timeline_path, pending['timeline'])
            self.pending_path.unlink()

    def read_state(self, query='', offset=0, limit=24):
        text = self.state_path.read_text()
        if MARKER in text:
            return state_page(text,self.max_chars,query=query,offset=offset,limit=limit)
        if len(text) > self.max_chars:
            raise ValueError('STATE.md exceeds its configured character budget.')
        return text

    def entries(self):
        # Markdown is the read source, not a separate JSON memory database.
        text = self.timeline_path.read_text()
        records = [json.loads(block) for block in re.findall(r'```json\n(.*?)\n```', text, re.S)]
        if len(re.findall(r'^```(?:json)?$', text, re.M)) != 2*len(records):
            raise ValueError('Malformed TIMELINE.md event block.')
        return records

    def prepare(self, segment, state, updates):
        if not isinstance(state, str) or not state.strip() or (MARKER not in state and len(state+'\n') > self.max_chars):
            raise ValueError('Current state is empty or exceeds its character budget.')
        if not isinstance(updates, list):
            raise ValueError('timeline_updates must be a list, possibly empty.')
        if len(json.dumps(updates, ensure_ascii=False)) > self.max_chars:
            raise ValueError('This timeline update batch exceeds its character budget.')
        existing = self.entries()
        known = {e['event_id']: e for e in existing}
        additions = []
        for index, source in enumerate(updates):
            event = deepcopy(source)
            event['event_id'] = f'E{segment:06d}-{index:03d}'
            supersedes = event.get('supersedes')
            if not isinstance(supersedes, list) or any(not isinstance(i, str) or i not in known for i in supersedes):
                raise ValueError('Corrections must name existing timeline event IDs.')
            if event['event_id'] in known:
                if known[event['event_id']] != event:
                    raise ValueError('An accepted event ID cannot be rewritten; append a correction.')
            else:
                additions.append(event)
        text = self.timeline_path.read_text()
        for event in additions:
            text += '\n## '+event['event_id']+'\n```json\n'+json.dumps(event, ensure_ascii=False, indent=2)+'\n```\n'
        return {'state': state+'\n', 'timeline': text,
                'accepted_event_ids': [f'E{segment:06d}-{i:03d}' for i in range(len(updates))]}

    def commit(self, prepared):
        replace_text(self.pending_path, json.dumps(prepared, ensure_ascii=False))
        self.recover()

    def read_timeline(self, query='', event_ids=None, from_seconds=None, to_seconds=None,
                      offset=0, limit=8, include_superseded=False):
        records = self.entries()
        superseded = {i for e in records for i in e['supersedes']}
        requested = set(event_ids or [])
        if requested - {e['event_id'] for e in records}:
            raise ValueError('Unknown event ID.')
        terms = re.findall(r'\w+', query.lower())
        matches = []
        for e in sorted(records, key=lambda e: (e['start_seconds'], e['event_id'])):
            if requested and e['event_id'] not in requested:
                continue
            if not requested and not include_superseded and e['event_id'] in superseded:
                continue
            if from_seconds is not None and e['end_seconds'] < float(from_seconds):
                continue
            if to_seconds is not None and e['start_seconds'] > float(to_seconds):
                continue
            if terms and not any(t in json.dumps(e, ensure_ascii=False).lower() for t in terms):
                continue
            matches.append({**e, 'superseded': e['event_id'] in superseded})
        offset, limit = max(0, int(offset)), max(1, min(24, int(limit)))
        selected = []
        for e in matches[offset:offset+limit]:
            if selected and len(json.dumps(selected+[e], ensure_ascii=False)) > self.max_chars:
                break
            selected.append(e)
        end = offset+len(selected)
        return {'events': selected, 'total_matches': len(matches),
                'next_offset': end if end < len(matches) else None}
