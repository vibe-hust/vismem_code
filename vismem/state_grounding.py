"""Join current facts, historical evidence and generator constraints.

This module never writes memory, chooses reference images, or claims to verify
pixels. The planner owns those judgments; the host resolves IDs and provenance.
"""
from copy import deepcopy
from .state_updates import parse_state

VERSION = 'evidence-v1'


def comparison_packet(state, events, archive, frame_ids, fact_ids):
    """Pair candidate pixels with latest recorded evidence for requested facts."""
    facts = parse_state(state)['facts']
    frame_ids = list(dict.fromkeys(frame_ids))
    fact_ids = list(dict.fromkeys(fact_ids))
    if not frame_ids or not fact_ids or len(fact_ids) > 24:
        raise ValueError('Supply candidate frame IDs and 1–24 relevant fact IDs.')
    for ident in frame_ids:
        archive.get(ident)
    superseded = {i for e in events for i in e.get('supersedes', [])}
    active = [e for e in events if e.get('event_id') not in superseded]
    checks, evidence = [], []
    for fid in fact_ids:
        if fid not in facts:
            raise ValueError('Unknown fact ID; use read_state first.')
        matches = [(e, c) for e in active for c in e.get('state_changes', [])
                   if c.get('fact_id') == fid]
        matches.sort(key=lambda item: (item[0]['end_seconds'], item[0].get('event_id', '')))
        latest = matches[-1] if matches else None
        after_ids = latest[1].get('after_evidence_ids', []) if latest else []
        evidence.extend(after_ids)
        checks.append({'fact_id': fid, 'current_fact': deepcopy(facts[fid]),
                       'latest_recorded_change': deepcopy(latest[1]) if latest else None,
                       'event_id': latest[0].get('event_id') if latest else None,
                       'evidence_status': 'recorded' if after_ids else 'not_indexed',
                       'candidate_precedes_recorded_change': {
                           ident: bool(latest and archive.frames[ident]['time_seconds'] < latest[0]['start_seconds'])
                           for ident in frame_ids}})
    return {'candidates': frame_ids, 'checks': checks,
            'evidence_frame_ids': list(dict.fromkeys(frame_ids + evidence)),
            'instruction': 'Compare each visible property with its last-known state and later evidence. '
                'Age alone is not a conflict. Missing indexed evidence is not proof of compatibility. '
                'Inspect additional history if needed. This tool does not select generator references.'}


def normalize_changes(events, facts, archive, known_ids):
    """Keep linked transitions only when their IDs/times are traceable; warn locally."""
    events = deepcopy(events)
    warnings = []
    for index, event in enumerate(events):
        accepted = []
        changes = event.get('state_changes', [])
        if not isinstance(changes, list):
            changes = []
            warnings.append({'event_index': index, 'reason': 'invalid_state_changes'})
        for change in changes:
            try:
                if not isinstance(change, dict) or change.get('fact_id') not in facts:
                    raise ValueError('unknown_fact_id')
                if any(not isinstance(change.get(k), str) or not change[k].strip() for k in ('before', 'after')):
                    raise ValueError('missing_before_after')
                for key in ('before_evidence_ids', 'after_evidence_ids'):
                    ids = change.get(key)
                    if not isinstance(ids, list) or (key == 'after_evidence_ids' and not ids):
                        raise ValueError('missing_transition_evidence')
                    if any(not isinstance(i, str) or i not in known_ids or i not in event['evidence_ids'] for i in ids):
                        raise ValueError('unlinked_transition_evidence')
                before = [archive.frames[i]['time_seconds'] for i in change['before_evidence_ids']]
                after = [archive.frames[i]['time_seconds'] for i in change['after_evidence_ids']]
                if (before and max(before) > min(after) + 0.1) or min(after) < event['start_seconds'] - 0.1:
                    raise ValueError('transition_evidence_order')
                accepted.append(deepcopy(change))
            except (KeyError, TypeError, ValueError) as error:
                warnings.append({'event_index': index, 'reason': str(error)})
        event['state_changes'] = accepted
    return events, warnings


def ground_plan(plan, state=None, *, known_ids=()):
    """Resolve Full's chosen facts after merging this turn; Summary uses its own text."""
    result = deepcopy(plan)
    warnings, resolved = [], []
    facts = parse_state(state)['facts'] if state is not None else None
    constraints = result.get('generation_constraints', [])
    if not isinstance(constraints, list):
        constraints = []
        warnings.append({'reason': 'invalid_generation_constraints'})
    for c in constraints:
        if not isinstance(c, dict) or c.get('treatment') not in ('preserve', 'change', 'uncertain'):
            warnings.append({'reason': 'invalid_constraint'})
            continue
        item = deepcopy(c)
        if not isinstance(c.get('target_state', ''), str):
            warnings.append({'reason': 'invalid_target_state'})
            continue
        if facts is not None:
            fact = facts.get(c.get('fact_id')) if isinstance(c.get('fact_id'), str) else None
            if fact is None:
                warnings.append({'reason': 'unknown_constraint_fact', 'fact_id': c.get('fact_id')})
                continue
            # The model cannot silently replace current evidence with its desired target.
            item.update(current_state=fact['value'], visibility=fact['visibility'],
                        last_confirmed_seconds=fact.get('last_confirmed_seconds'),
                        uncertainty=fact.get('uncertainty', ''), spatial=deepcopy(fact.get('spatial')))
        elif not isinstance(c.get('current_state'), str) or not c['current_state'].strip():
            warnings.append({'reason': 'missing_summary_constraint'})
            continue
        if c['treatment'] == 'change' and not str(c.get('target_state', '')).strip():
            item['treatment'] = 'uncertain'
            warnings.append({'reason': 'missing_target_state', 'fact_id': c.get('fact_id')})
        resolved.append(item)
    result['resolved_generation_constraints'] = resolved
    for ref in result.get('references', []):
        checks = ref.get('state_checks', [])
        if not isinstance(checks, list) or not checks:
            warnings.append({'frame_id': ref['frame_id'], 'reason': 'missing_property_comparison'})
            continue
        for check in checks:
            if not isinstance(check, dict):
                warnings.append({'frame_id': ref['frame_id'], 'reason': 'invalid_property_comparison'})
                continue
            if facts is not None and (not isinstance(check.get('fact_id'), str) or check['fact_id'] not in facts):
                warnings.append({'frame_id': ref['frame_id'], 'reason': 'unknown_comparison_fact'})
            ids = check.get('evidence_ids', [])
            if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or i not in known_ids for i in ids):
                warnings.append({'frame_id': ref['frame_id'], 'reason': 'comparison_pixels_not_viewed'})
            if check.get('comparison') in ('conflict', 'unknown'):
                warnings.append({'frame_id': ref['frame_id'], 'reason': 'selected_reference_state_'+check['comparison']})
    result['state_grounding_version'] = VERSION
    result['state_grounding_warnings'] = warnings
    return result


def constraint_prose(plan):
    """Render resolved facts only; no retrieval, memory reads or new state inference."""
    sentences = []
    for c in plan.get('resolved_generation_constraints', []):
        text = c['current_state'].rstrip('.') + '.'
        spatial = c.get('spatial')
        if spatial:
            text += f" Scene relation: {spatial['relation']} relative to {spatial['anchor']}."
        if 'visibility' in c:
            text += f" Last confirmed at {c.get('last_confirmed_seconds')} seconds; visibility: {c['visibility']}."
            if c.get('uncertainty'):
                text += ' Observation uncertainty: ' + c['uncertainty'] + '.'
        if c['treatment'] == 'preserve':
            text += ' Preserve this last-observed state when the subject is visible again.'
        elif c['treatment'] == 'change':
            text += ' Starting from that state, the requested change is: ' + c['target_state'].rstrip('.') + '.'
        else:
            text += ' This property is uncertain; do not turn the intended outcome into an established fact.'
        sentences.append(text)
    return ' '.join(sentences)


INSTRUCTIONS = '''State grounding evidence-v1:
Separate observed action from observed outcome. Touching/moving an object does
not confirm its requested destination. Returning to an earlier CAMERA framing
does not restore earlier OBJECT states. Preserve actual observed outcomes.
For every generator reference, state_checks compares each relevant visible
property (including conflicting objects, not only desired appearance) with the
latest evidence: reference_value, match/conflict/unknown, evidence_ids and use.
Record uncertainty instead of generic "everything unchanged". An old frame can
be fully appropriate for an unchanged property. Prefer a compatible whole frame;
crop only when it isolates necessary information, or omit an unnecessary conflict.
Keep generation_constraints concise: current_state is observed knowledge;
treatment=preserve/change/uncertain; target_state is an instruction, not memory.
Include relevant position/orientation/contents/condition, not the entire history.
The host copies these constraints into the six-section generator prompt. Make
render_description consistent with them; no lost state hidden only in observations.
'''

DOCUMENT_INSTRUCTIONS = '''Full document responsibilities:
STATE facts describe one entity/property each. For position use spatial={anchor,
relation} with a stable scene/object anchor. Screen-left/right belongs in captions,
not persistent scene position. For unknown geometry say unknown explicitly.
STATE has no frame IDs. Goal action_observed and outcome_observed are separate;
outcome_status is confirmed/partial/unverified/failed. Only a confirmed observed
outcome permits completed. Partial goals remain pending; do not add video retries.
TIMELINE state_changes links fact_id to before/after and before_evidence_ids/
after_evidence_ids, also listed in the event's evidence_ids. Initial observations
may use before="unknown" and no before evidence. Retain uncertainty in the event.
Later genuine changes do not supersede valid older observations; supersedes is
only for correcting erroneous records. Link facts using their stable IDs.
Use compare_reference_states(candidate_frame_ids, fact_ids) to view candidate and
latest indexed evidence together. It reports missing links explicitly; use existing
read/search/inspect tools for unindexed history or this turn's newly observed changes.
In generation_constraints use fact_id from STATE (including this turn's updates).
The host resolves current_state from the merged STATE; target_state never updates it.
'''
