"""Gemini Interactions transport for the visual-memory session."""
import base64
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.parse
import urllib.request
from .session_memory import PREFIX

class VLMRequestError(RuntimeError):
    def __init__(self, provider, http_status):
        self.http_status = http_status
        super().__init__(f'{provider} HTTP {http_status}')

def materialize(value, images):
    if isinstance(value, dict):
        if 'functionResponse' in value:
            result = {k: materialize(v, images) for k, v in value.items()}
            for source, part in zip(value['functionResponse'].get('parts', []),
                                    result['functionResponse'].get('parts', [])):
                if set(source) == {'archive_image'}:
                    part['inlineData']['displayName'] = source['archive_image']
            return result
        if set(value) == {'archive_image'}:
            image = images[value['archive_image']]
            data = image.get('data')
            if data is None:
                data = base64.b64encode(Path(image['path']).read_bytes()).decode()
            return {'inlineData': {'mimeType': image.get('mime_type', 'image/png'), 'data': data}}
        return {k: materialize(v, images) for k, v in value.items()}
    if isinstance(value, list):
        return [materialize(v, images) for v in value]
    return value


class GeminiSessionTransport:
    def __init__(self, model='gemini-3.8-flash', max_output_tokens=32768, sender=None):
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.timeout = 900
        self.sender = sender or self.post

    def post(self, method, body):
        key = os.environ.get('GEMINI_API_KEY')
        if not key:
            raise ValueError('GEMINI_API_KEY is not configured.')
        url = ('https://generativelanguage.googleapis.com/v1beta/interactions' if method == 'interactions' else
               'https://generativelanguage.googleapis.com/v1beta/models/' + urllib.parse.quote(self.model, safe='') + ':' + method)
        request = urllib.request.Request(url, data=json.dumps(body).encode(),
                   headers={'Content-Type': 'application/json', 'x-goog-api-key': key})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            error = VLMRequestError('gemini', e.code)
            # Retain provider evidence, never the authenticated request/headers.
            payload = e.read(65537)
            error.provider_error = {'body': payload[:65536].decode('utf-8', errors='replace').replace(key, '[REDACTED]'),
                                    'truncated': len(payload) > 65536}
            raise error from None

    def request(self, prompt, images, schema):
        if not prompt.startswith(PREFIX):
            raise ValueError('This controller serves session requests only.')
        start = time.perf_counter()
        envelope = json.loads(prompt[len(PREFIX):])
        if envelope.get('api_protocol') == 'interactions':
            from .session_interactions import request_interaction
            if envelope['max_output_tokens'] != self.max_output_tokens:
                raise ValueError('Controller output budget differs from session settings.')
            return request_interaction(self, envelope, images)
        raise ValueError('Expected the Gemini Interactions protocol')
