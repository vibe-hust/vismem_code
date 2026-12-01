"""Failure evidence and bounded, resumable capacity-probe accounting (CPU only)."""
import json
import re
from pathlib import Path


class ProbeStop(RuntimeError):
    def __init__(self, reason, message):
        self.reason = reason
        super().__init__(message)


def failure_info(error):
    result = {'error_type': type(error).__name__, 'http_status': getattr(error, 'http_status', None)}
    if hasattr(error, 'provider_error'):
        result['provider_error'] = error.provider_error
    if isinstance(error, ProbeStop):
        result['stop_reason'] = error.reason
    return result


def classify_failure(info):
    """Conservative classification; only explicit provider evidence implies capacity."""
    if info.get('stop_reason'):
        return info['stop_reason']
    status = info.get('http_status')
    if status == 413:
        return 'request_size_limit'
    if status == 429:
        return 'rate_limit'
    if info.get('error_type') in ('TimeoutError', 'URLError', 'ConnectionError') or status in (408, 504):
        return 'transport_failure'
    message = json.dumps(info.get('provider_error', ''), ensure_ascii=False).lower()
    if status in (400, 422) and (
        re.search(r'(?:input|prompt|context).{0,100}(?:token|length|size).{0,100}(?:exceed|too long|too large)', message)
        or 'maximum context length' in message
        or re.search(r'context (?:window|length).{0,50}exceed', message)
    ):
        return 'provider_context_limit'
    return 'other_api_failure'


def boundary_report(root, reason):
    """Summarize raw logs without turning missing counts into zero or an exact limit."""
    last_success, first_failure = None, None
    for path in sorted((Path(root)/'calls').glob('call-*.json')):
        record = json.loads(path.read_text())
        reply = record.get('reply', record.get('failure_diagnostics', {}))
        entry = {'call': path.name, 'input_frame_count': len(record['input_frame_ids']),
                 'observed_until_seconds': record.get('observed_until_seconds'),
                 'preflight_tokens': reply.get('count_tokens', {}).get('totalTokens'),
                 'usage': reply.get('usage'), 'seconds': record.get('seconds'),
                 'api_dispatched': record.get('api_dispatched'),
                 'generation_attempted': reply.get('generation_attempted'),
                 'failure_phase': reply.get('failure_phase'),
                 'error_type': reply.get('error_type', record.get('error_type'))}
        if reply.get('complete') and not record.get('error_type'):
            last_success = entry
        elif record.get('error_type') and first_failure is None:
            first_failure = entry
    return {'stop_reason': reason, 'context_limit_confirmed': reason == 'provider_context_limit',
            'last_successful_request': last_success, 'first_failed_request': first_failure,
            'exact_context_limit': None}
