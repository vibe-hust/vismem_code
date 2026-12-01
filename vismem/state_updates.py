"""Incremental STATE.md records. Evidence image IDs remain in TIMELINE.md."""
from copy import deepcopy
import json
import math
import re

MARKER = '<!-- persistent-state-v2 -->'


def parse_state(text):
    if MARKER not in text:
        return {'facts': {}, 'goals': {}, 'conflicts': {}}
    return json.loads(text.split(MARKER+'\n```json\n', 1)[1].split('\n```', 1)[0])


def render_state(records):
    return '# Current state\nOmitted records persist. Times denote actual observations, not update times.\n'+MARKER+'\n```json\n'+json.dumps(records, ensure_ascii=False, indent=2)+'\n```\n'


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _time(value, seen_times):
    return (not isinstance(value, bool) and isinstance(value, (float, int)) and math.isfinite(value)
            and any(abs(value-t) <= 0.101 for t in seen_times))


def merge_state(previous, updates, *, goal_id, goal_text, seen_times, max_chars, goal_start_seconds=0, grounded=False):
    """Reject individual malformed patches, not the generation plan; retain prior facts."""
    records=deepcopy(parse_state(previous)); warnings=[]
    if goal_text and goal_id not in records['goals']:
        records['goals'][goal_id]={'requirement':goal_text, 'status':'unverified',
                                  'assessment':'No supported completion assessment recorded.', 'earliest_completion_seconds':goal_start_seconds}
    if not isinstance(updates, dict):
        warnings.append({'reason':'missing_state_updates'});updates={}
    for kind in ('facts', 'goals', 'conflicts'):
        patches=updates.get(kind, [])
        if not isinstance(patches,list):
            warnings.append({'kind':kind,'reason':'expected_update_list'});continue
        for patch in patches:
            ident=patch.get('id') if isinstance(patch,dict) else None
            try:
                if not isinstance(ident,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',ident):
                    raise ValueError('invalid_stable_id')
                if len(json.dumps(patch,ensure_ascii=False))+600>max_chars:raise ValueError('individual_patch_exceeds_budget')
                old=records[kind].get(ident)
                if kind=='facts':
                    if not all(_text(patch.get(k)) for k in ('value','visibility')):raise ValueError('missing_fact')
                    visibility=patch['visibility'];stamp=patch.get('last_confirmed_seconds')
                    if visibility not in ('visible','occluded','unknown'):raise ValueError('invalid_visibility')
                    if not all(isinstance(patch.get(k),str) for k in ('uncertainty','change_explanation')):raise ValueError('missing_fact_explanation')
                    if visibility=='visible':
                        if not _time(stamp,seen_times):raise ValueError('confirmation_time_not_viewed')
                        if old and old.get('last_confirmed_seconds') is not None and stamp<old['last_confirmed_seconds']:
                            raise ValueError('historical_observation_cannot_replace_newer_fact')
                    elif old:
                        # Hiding or forgetting an object never moves it or refreshes its clock.
                        if patch['value']!=old['value'] or stamp!=old.get('last_confirmed_seconds'):
                            warnings.append({'kind':kind,'id':ident,'reason':'hidden_fact_kept_last_value_and_time'})
                        patch={**patch,'value':old['value'],'last_confirmed_seconds':old.get('last_confirmed_seconds')}
                    elif stamp is not None and not _time(stamp,seen_times):raise ValueError('confirmation_time_not_viewed')
                    value={k:patch[k] for k in ('value','visibility','last_confirmed_seconds','uncertainty','change_explanation')}
                    if grounded:
                        # Entity/property identify a fact, not an evidence frame. Keep them
                        # stable across visibility changes; spatial metadata is scene-relative.
                        for key in ('entity', 'property'):
                            entry = patch.get(key, (old or {}).get(key))
                            if not _text(entry):raise ValueError('missing_fact_'+key)
                            if old and old.get(key) and entry != old[key]:raise ValueError('fact_identity_changed')
                            value[key] = entry
                        if value['property'] not in ('position','orientation','appearance','contents','condition','identity','other'):
                            raise ValueError('unknown_fact_property')
                        if old and visibility != 'visible':
                            spatial = old.get('spatial')
                        else:
                            spatial = patch.get('spatial')
                            if spatial is None and old and patch['value'] == old['value']:
                                spatial = old.get('spatial')
                        if value['property'] == 'position':
                            if not isinstance(spatial, dict) or not all(_text(spatial.get(k)) for k in ('anchor','relation')):
                                raise ValueError('position_requires_scene_anchor_and_relation')
                            value['spatial'] = {k:spatial[k] for k in ('anchor','relation')}
                    if old and old['value']!=value['value'] and not value['change_explanation'].strip():
                        cid='gap-'+ident
                        records['conflicts'].setdefault(cid,{'description':'Unobserved change of '+ident,
                            'previous_value':old['value'],'previous_confirmed_seconds':old.get('last_confirmed_seconds'),
                            'status':'open','assessment':'Recheck history or retain uncertainty; current pixels do not prove a transition.'})
                        records['conflicts'][cid]['latest_value']=value['value']
                    records[kind][ident]=value
                elif kind=='goals':
                    if old is None:raise ValueError('unknown_goal_id')
                    if patch.get('status') not in ('unverified','failed','completed'):raise ValueError('invalid_goal_status')
                    if not _text(patch.get('assessment')):raise ValueError('missing_goal_assessment')
                    if patch['status']=='completed' and (not _time(patch.get('observed_at_seconds'),seen_times) or patch['observed_at_seconds']<old.get('earliest_completion_seconds',0)):
                        raise ValueError('completion_requires_viewed_time')
                    outcome = {}
                    if grounded:
                        outcome = {k:patch.get(k) for k in ('action_observed','outcome_observed','outcome_status')}
                        valid = (all(_text(outcome[k]) for k in ('action_observed','outcome_observed'))
                                 and outcome['outcome_status'] in ('confirmed','partial','unverified','failed'))
                        if patch['status'] == 'completed' and (not valid or outcome['outcome_status'] != 'confirmed'):
                            patch={**patch,'status':'unverified'}
                            warnings.append({'kind':kind,'id':ident,'reason':'completion_outcome_not_confirmed'})
                        if not valid:
                            outcome={}
                            warnings.append({'kind':kind,'id':ident,'reason':'missing_action_outcome_assessment'})
                    records[kind][ident]={**old,**{k:patch.get(k) for k in ('status','assessment','observed_at_seconds')},**outcome}
                else:
                    if patch.get('status') not in ('open','resolved') or not _text(patch.get('assessment')):raise ValueError('invalid_conflict_assessment')
                    if patch['status']=='resolved' and (old is None or not _time(patch.get('observed_at_seconds'),seen_times)):
                        raise ValueError('resolution_requires_existing_conflict_and_viewed_time')
                    if not _text(patch.get('description')):raise ValueError('missing_conflict_description')
                    records[kind][ident]={**(old or {}),**{k:patch.get(k) for k in ('description','status','assessment','observed_at_seconds')}}
            except (ValueError,TypeError,KeyError) as error:
                warnings.append({'kind':kind,'id':ident,'reason':str(error)})
    # Resolved items stay in committed plan/call audit (the model also writes outcomes to TIMELINE), not in working memory.
    for kind,status in [('goals','completed'),('conflicts','resolved')]:
        records[kind]={k:v for k,v in records[kind].items() if v['status']!=status}
    return render_state(records),warnings


def state_page(text, max_chars, *, offset=0, limit=24, query=''):
    records=parse_state(text)
    terms=query.lower().split()
    ordered=[(kind,key,value) for kind in ('goals','conflicts','facts')
             for key,value in records[kind].items()
             if not terms or any(t in (key+' '+json.dumps(value,ensure_ascii=False)).lower() for t in terms)]
    offset=max(0,int(offset));limit=max(1,min(64,int(limit)));page={'facts':{},'goals':{},'conflicts':{}}
    end=offset
    for kind,key,value in ordered[offset:offset+limit]:
        page[kind][key]=value
        if len(render_state(page))+200>max_chars:
            del page[kind][key]
            if end==offset:raise ValueError('One state record exceeds the response budget.')
            break
        end+=1
    return render_state(page)+f'\nState records {offset}:{end} of {len(ordered)}. '+(
        f'Use read_state(offset={end}) to continue; omitted records still exist on disk.\n' if end<len(ordered) else 'End of records.\n')


STATE_PATCH_INSTRUCTIONS = '''Maintain STATE.md and TIMELINE.md in the same commit_plan; no separate write call.
TIMELINE receives only new observed events/corrections, with viewed evidence_ids and accurate
time intervals. Record initial layouts and important before/after changes; use supersedes
for explicit corrections to read event IDs. Never fill unseen intervals with assumed stability.
STATE is read from disk each request, and both documents survive resets.
STATE update mode is incremental. state_notes is an observation narrative for
this call's audit, not a replacement document. Put persistent knowledge in
state_updates.facts/goals/conflicts; omitted records survive unchanged. Use the
stable IDs already in STATE. Each fact ID denotes one object's one property. Reuse unchanged values verbatim, rather than creating paraphrased duplicates.
Store only task-relevant facts, including hidden objects needed for future revisits.
visible means pixels confirm the value at last_confirmed_seconds; occluded/unknown
must keep the previous value and last-confirmed time (or null if never observed).
Do not copy the current video clock onto unseen objects. An unexpected changed
value without an observed transition needs an open conflict, even if current pixels
are clear. change_explanation names the observed transition/correction; leave it
empty when the transition is not observed. Existing conflicts require an explicit
resolved patch with observed support; do not resolve them merely because time passed.
The host supplies observed_goal_id for the just-generated authored requirement.
Assess it as completed, failed, or unverified. completed requires an explanation
of observed accomplishment and observed_at_seconds from viewed evidence. A partial
or ambiguous result stays failed/unverified. Carry failed goals forward; the host
uses a fixed segment budget and will NOT silently add retries. Execute the supplied
next_action; adapt only what the observed starting state requires, explain the
adaptation in observations, and preserve its essential requested outcome.
Completed goals/resolved conflicts leave working STATE; record their observed
outcomes in TIMELINE. STATE may be paginated: use read_state query/offset to find records not in the initial page. STATE contains no frame IDs, paths or captions; evidence is
in TIMELINE. Use read_timeline and inspect_frames to check conflicts or recover
missing detail. Current pixels establish current state, not an unobserved transition.
Return an action_summary naming the specific next action and intended visible
outcome in one concise English sentence. Do not sacrifice action, contacts or
end state merely to shorten render_description. For each historical reference,
inspect its pixels first if they are absent from the current window. State attributes to retain and excluded_attributes (obsolete held objects, pose,
position or state). Prefer compatible evidence; whole images also condition the
generator, even when text names only one attribute. Use zero history images when
none adds useful evidence. Do not select a fixed number out of habit.
'''
