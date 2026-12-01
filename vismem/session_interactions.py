"""Incremental Gemini Interactions wire format; durable state belongs to Session."""
import hashlib
import json
import time
from copy import deepcopy


def fingerprint(envelope):
    fields = {k: envelope[k] for k in ('contents', 'system', 'declarations', 'max_output_tokens')}
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def delta_contents(envelope):
    prefix = envelope.get('context_prefix_length', 0)
    messages = envelope['contents'][prefix:]
    state = envelope.get('interaction_state') or {}
    if state and state['window'] != envelope['session_window']:
        raise ValueError('Interaction belongs to another context window.')
    cursor = state.get('cursor', 0)
    if not 0 <= cursor <= len(messages):
        raise ValueError('Interaction cursor exceeds the local conversation.')
    return messages[cursor:]


def content_parts(parts):
    result = []
    for part in parts:
        if 'text' in part:
            result.append({'type': 'text', 'text': part['text']})
        elif 'inlineData' in part:
            data = part['inlineData']
            result.append({'type': 'image', 'mime_type': data['mimeType'], 'data': data['data']})
        elif 'fileData' in part:
            data = part['fileData']
            result.append({'type': 'image', 'mime_type': data['mimeType'], 'uri': data['fileUri']})
    return result


def input_steps(contents):
    steps = []
    for message in contents:
        ordinary = content_parts(message['parts'])
        if ordinary:
            steps.append({'type': 'model_output' if message['role'] == 'model' else 'user_input',
                          'content': ordinary})
        for part in message['parts']:
            if 'functionResponse' in part:
                call = part['functionResponse']
                steps.append({'type': 'function_result', 'name': call['name'], 'call_id': call['id'],
                              'result': [{'type': 'text', 'text': json.dumps(call['response'])}]
                                        + content_parts(call.get('parts', []))})
            elif 'functionCall' in part:
                # Existing generated steps must remain on their server chain, never reconstructed.
                raise ValueError('Unsent model tool call: use the saved interaction checkpoint.')
    return steps


def normalized_usage(raw):
    names = {'total_input_tokens': 'promptTokenCount', 'total_output_tokens': 'candidatesTokenCount',
             'total_tokens': 'totalTokenCount', 'total_thought_tokens': 'thoughtsTokenCount',
             'total_cached_tokens': 'cachedContentTokenCount'}
    usage = {value: raw[key] for key, value in names.items() if key in raw}
    if 'input_tokens_by_modality' in raw:
        usage['promptTokensDetails'] = [{'modality': v['modality'].upper(), 'tokenCount': v['tokens']}
                                       for v in raw['input_tokens_by_modality']]
    return usage


def request_interaction(backend, envelope, images):
    from .session_transport import materialize
    started = time.perf_counter()
    if envelope.get('capacity_mode', 'managed') != 'managed':
        raise ValueError('Capacity probes retain the explicit-history transport.')
    state = envelope.get('interaction_state') or {}
    delta = delta_contents(envelope)
    if not delta:
        raise ValueError('No new interaction input; replay the checkpointed reply instead.')
    wire = materialize(delta, {f['id']: f for f in images})
    prefix = envelope['contents'][:envelope.get('context_prefix_length', 0)]
    state_text = '\n\n'.join(p['text'] for m in prefix if m['role'] == 'user'
                             for p in m['parts'] if 'text' in p)
    system = envelope['system'] + '\n\nCurrent authoritative task and memory:\n' + state_text
    count_body = {'generateContentRequest': {
        'model': 'models/' + backend.model, 'contents': wire,
        'systemInstruction': {'parts': [{'text': system}]},
        'tools': [{'functionDeclarations': envelope['declarations']}]}}
    result = {'provider': 'gemini', 'model': backend.model, 'endpoint_kind': 'interactions_stateful',
              'complete': False, 'budget_exceeded': False, 'generation_attempted': False,
              'previous_interaction_id': state.get('id'),
              'settings': {'thinking_level': 'medium', 'max_output_tokens': envelope['max_output_tokens']},
              'budget': {'input_limit': envelope['input_limit'], 'request_input_ceiling': envelope['input_ceiling'],
                         'reserve_tokens': envelope['reserve_tokens'], 'output_limit_separate': envelope['max_output_tokens']}}
    try:
        count = backend.sender('countTokens', count_body)
        tokens = count['totalTokens']
        if type(tokens) is not int or tokens < 0:
            raise ValueError('Invalid incremental token count.')
        # The prior provider total includes retained output/thoughts. Counting the new
        # system/tools again is deliberately conservative, not an exact context count.
        estimate = state.get('retained_tokens', 0) + tokens
        result.update(count_tokens=count, estimated_context_tokens=estimate,
                      budget_count_method='previous_provider_total_plus_new_input_with_system',
                      preflight_over_limit=estimate > envelope['input_ceiling'])
        if result['preflight_over_limit']:
            result['budget_exceeded'] = True
            return result
        body = {'model': backend.model, 'store': True, 'input': input_steps(wire),
                'system_instruction': system,
                'tools': [{'type': 'function', **d} for d in envelope['declarations']],
                'generation_config': {'max_output_tokens': envelope['max_output_tokens'], 'thinking_level': 'medium',
                    'tool_choice': {'allowed_tools': {'mode': 'any', 'tools': [d['name'] for d in envelope['declarations']]}}}}
        if state.get('id'):
            body['previous_interaction_id'] = state['id']
        result['generation_attempted'] = True
        raw = backend.sender('interactions', body)
        usage = normalized_usage(raw.get('usage', {}))
        parts = []
        for step in raw.get('steps', []):
            if step['type'] == 'function_call':
                parts.append({'functionCall': {'id': step['id'], 'name': step['name'], 'args': step['arguments']}})
            elif step['type'] == 'model_output':
                parts.extend({'text': p['text']} for p in step['content'] if p['type'] == 'text')
        if not raw.get('id') or type(usage.get('totalTokenCount')) is not int:
            raise ValueError('Interaction response lacks durable ID or usage.')
        # Function calls end a complete model turn with requires_action. The
        # interaction awaits our tool result; it is not a truncated generation.
        complete = raw.get('status') == 'completed' or (
            raw.get('status') == 'requires_action' and any('functionCall' in p for p in parts))
        result.update(raw=raw, usage=usage, returned_model=raw.get('model'),
                      complete=complete, content={'role': 'model', 'parts': parts})
        result['interaction_state'] = {'id': raw['id'], 'window': envelope['session_window'],
            'cursor': len(envelope['contents']) - envelope.get('context_prefix_length', 0) + 1,
            'retained_tokens': usage['totalTokenCount']}
        actual = usage.get('promptTokenCount', 0)
        result['actual_over_limit'] = actual > envelope['input_ceiling']
        result['actual_over_input_limit'] = actual > envelope['input_limit']
        return result
    except Exception as error:
        error.session_diagnostics = result
        raise
    finally:
        result['timing'] = {'total_seconds': time.perf_counter() - started}
