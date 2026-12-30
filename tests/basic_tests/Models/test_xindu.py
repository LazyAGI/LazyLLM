import json
from io import BytesIO

import pytest
import requests

import lazyllm
from lazyllm.module.llms.onlinemodule.supplier.xindu import XinduChat


def test_xindu_is_a_separate_chat_source():
    with lazyllm.config.temp('xindu_api_key', 'fixture'):
        chat = lazyllm.OnlineChatModule(source='xindu')
    assert isinstance(chat, XinduChat)
    assert chat.series == 'xindu'
    assert chat._base_url == 'https://xindu.xyz/v1'
    assert chat._chat_url == 'https://xindu.xyz/v1/responses'
    assert chat._header['Authorization'] == 'Bearer fixture'


def test_no_openai_key_fallback_or_keyless_requests(monkeypatch):
    monkeypatch.setattr(requests, 'post', lambda *args, **kwargs: pytest.fail('unexpected provider request'))
    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: pytest.fail('unexpected catalog request'))
    with lazyllm.config.temp('xindu_api_key', ''), lazyllm.config.temp('openai_api_key', 'unrelated'):
        with pytest.raises(ValueError):
            lazyllm.OnlineChatModule(source='xindu')
        with pytest.raises(ValueError):
            lazyllm.OnlineChatModule(source='xindu', api_key='  ')
        chat = lazyllm.OnlineChatModule(source='xindu', api_key='auto')
        assert not chat._validate_api_key()
        with pytest.raises(ValueError):
            chat._prepare_request_headers(chat._chat_url)


@pytest.mark.parametrize('model, endpoint', [
    ('gpt-6.3-astra', 'responses'),
    ('claude-opus-5-6', 'chat/completions'),
    ('gemini-4-argon', 'chat/completions'),
])
@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('override', [False, True])
def test_xindu_wire_protocol(monkeypatch, model, endpoint, stream, override):
    requests_seen = []

    def post(url, **kwargs):
        requests_seen.append((url, kwargs['headers']['Authorization'], kwargs['json']))
        if endpoint == 'responses':
            payload = {'output': [{'type': 'message', 'content': [{'type': 'output_text', 'text': 'OK'}]}]}
            event = {'type': 'response.completed', 'response': payload}
        else:
            payload = {'choices': [{'index': 0, 'message': {'content': 'OK'}, 'finish_reason': 'stop'}]}
            event = {'choices': [{'index': 0, 'delta': {'content': 'OK'}, 'finish_reason': 'stop'}]}
        body = f'data: {json.dumps(event)}\n\ndata: [DONE]\n\n' if stream else json.dumps(payload)
        response = requests.Response()
        response.status_code = 200
        response.raw = BytesIO(body.encode())
        response._content = body.encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests, 'post', post)
    other = 'claude-opus-5-6' if endpoint == 'responses' else 'gpt-6.3-astra'
    chat = lazyllm.OnlineModule(model=other if override else model, source='xindu', api_key='fixture', stream=stream)
    assert chat('Hello', **({'model': model} if override else {})) == 'OK'
    (url, key, body), = requests_seen
    assert url == f'https://xindu.xyz/v1/{endpoint}'
    assert key == 'Bearer fixture'
    assert body['model'] == model
    assert ('input' in body) == (endpoint == 'responses')
    assert ('messages' in body) == (endpoint == 'chat/completions')


def test_xindu_key_does_not_replace_an_existing_source():
    with lazyllm.config.temp('default_source', 'openai'), lazyllm.config.temp('default_key', 'ordinary'), \
            lazyllm.config.temp('xindu_api_key', 'dedicated'):
        default = lazyllm.OnlineChatModule()
        assert default.series == 'openai'
        assert default._header['Authorization'] == 'Bearer ordinary'
        selected = lazyllm.OnlineChatModule(source='xindu')
        assert selected._header['Authorization'] == 'Bearer dedicated'
