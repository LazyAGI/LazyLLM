import json

import pytest
import requests

import lazyllm


def reply(payload, status=200):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    response._content_consumed = True
    return response


@pytest.mark.parametrize('suffix', ['', '/', '///', '/chat/completions', '/models/', '/responses'])
def test_catalog_and_validation_keep_the_api_root_and_query(monkeypatch, suffix):
    calls = []
    catalog = {'data': [], 'error': None}

    def fetch(url, **kwargs):
        calls.append((url, kwargs['headers']['Authorization']))
        return reply(catalog)

    monkeypatch.setattr(requests, 'get', fetch)
    chat = lazyllm.OnlineChatModule(source='openai', api_key='fixture',
                                    url=f'https://relay.invalid/team/v1{suffix}?version=2')
    assert chat._get_models_list() == catalog
    assert chat._validate_api_key()
    assert calls == [('https://relay.invalid/team/v1/models?version=2', 'Bearer fixture')] * 2


@pytest.mark.parametrize('payload', [
    {'error': {'message': 'private upstream message'}, 'data': [{'id': 'stale'}]},
    {'error': 'denied', 'data': []},
    {'data': {}},
    [],
])
def test_an_http_200_failure_is_neither_a_valid_key_nor_a_catalog(monkeypatch, payload):
    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: reply(payload))
    chat = lazyllm.OnlineChatModule(source='openrouter', api_key='fixture')
    assert not chat._validate_api_key()
    with pytest.raises(requests.RequestException) as exc:
        chat._get_models_list()
    assert 'private upstream message' not in str(exc.value)


def test_key_validation_does_not_use_a_supplier_static_list(monkeypatch):
    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: reply({}, 401))
    chat = lazyllm.OnlineChatModule(source='glm', api_key='fixture')
    assert chat._get_models_list()
    assert not chat._validate_api_key()


@pytest.mark.parametrize('source, endpoint', [('openai', 'chat/completions'), ('openai_responses', 'responses')])
def test_models_can_be_a_deployment_prefix_for_inference(source, endpoint):
    chat = lazyllm.OnlineChatModule(source=source, api_key='fixture', url='https://relay.invalid/models')
    assert chat._chat_url == f'https://relay.invalid/models/{endpoint}'


def test_non_json_content_is_not_a_valid_credential(monkeypatch):
    response = reply(None)
    response._content = b'<html>Sign in</html>'
    monkeypatch.setattr(requests, 'get', lambda *args, **kwargs: response)
    assert not lazyllm.OnlineChatModule(source='openai', api_key='fixture')._validate_api_key()
