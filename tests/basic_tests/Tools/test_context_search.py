import json

import httpx
import pytest

import lazyllm
from lazyllm.common import KeyAuthError
from lazyllm.tools.tools import ContextSearch
from lazyllm.tools.tools.search import ContextSearch as SearchExport


def _unexpected_request(*args, **kwargs):
    pytest.fail('Unexpected HTTP request')


@pytest.fixture
def mock_http(monkeypatch):
    def install(handler):
        client = httpx.Client(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(httpx, 'request', client.request)
        return client

    return install


@pytest.mark.parametrize('limit', [1, 100])
def test_context_search_contract(mock_http, limit):
    def respond(request):
        assert request.method == 'POST'
        assert str(request.url) == 'https://api.context.dev/v1/search'
        assert request.headers['Authorization'] == 'Bearer fixture-key'
        assert json.loads(request.content) == {'query': 'LazyLLM', 'limit': limit}
        assert request.extensions['timeout']['read'] == 7
        return httpx.Response(200, json={'results': [
            None,
            {'title': 'Missing link'},
            {'url': 'file:///tmp/page'},
            {'url': 'https://example.com/\ninvalid'},
            {'url': 'https://[invalid'},
            {'url': 'https://user@example.com'},
            *[{'title': 'Fixture title', 'url': f'https://example.com/{i}', 'description': 'x' * 750,
               'published_at': '2026-12-20T00:00:00Z', 'other': 'ignored'} for i in range(101)],
        ]})

    with mock_http(respond):
        results = ContextSearch(api_key='fixture-key', timeout=7)('  LazyLLM \t', max_results=limit,
                                                                  raise_on_error=True)

    assert [result['url'] for result in results] == [f'https://example.com/{i}' for i in range(limit)]
    assert results[0] == {
        'title': 'Fixture title', 'url': 'https://example.com/0', 'snippet': 'x' * 700, 'source': 'context',
        'extra': {'published_at': '2026-12-20T00:00:00Z', 'truncated': True},
    }


def test_context_search_resolves_dynamic_key_per_request(mock_http):
    seen = []

    def respond(request):
        seen.append(request.headers['Authorization'])
        assert json.loads(request.content)['limit'] == 10
        return httpx.Response(200, json={'results': [
            {'url': 'https://example.com', 'title': ['bad'], 'description': {'bad': True}, 'published_at': 7},
        ]})

    search = ContextSearch(source_name='custom-context')
    with mock_http(respond):
        for key in ('first-fixture', 'second-fixture'):
            with lazyllm.config.temp('dynamic_tool_auth', {'custom-context': key}):
                assert search.search('LazyLLM') == [
                    {'title': '', 'url': 'https://example.com', 'snippet': '', 'source': 'custom-context'},
                ]
            for invalid in ([key, 'unconfigured-fixture'], (key,)):
                with lazyllm.config.temp('dynamic_tool_auth', {'custom-context': invalid}):
                    with pytest.raises(ValueError, match='single non-empty API key'):
                        search.search('LazyLLM')
    assert seen == ['Bearer first-fixture', 'Bearer second-fixture']


@pytest.mark.parametrize('key', ['', ' ', ' leading', 'bad key', 'bad\r\nkey', 'bad\x00key', 'bad\x7fkey', '密钥'])
@pytest.mark.parametrize('dynamic', [False, True])
def test_context_search_rejects_invalid_key_without_dispatch(mock_http, key, dynamic):
    with mock_http(_unexpected_request), lazyllm.config.temp('dynamic_tool_auth', {'context': key}):
        with pytest.raises(ValueError, match='single non-empty API key'):
            ContextSearch(api_key=None if dynamic else key).search('LazyLLM')


@pytest.mark.parametrize('key', [['first-fixture', 'second-fixture'], ('first-fixture',), 123])
def test_context_search_rejects_static_key_collections_and_non_strings(mock_http, key):
    with mock_http(_unexpected_request), pytest.raises(ValueError, match='single non-empty API key'):
        ContextSearch(api_key=key)


@pytest.mark.parametrize('query, limit, error', [
    (' ', 3, 'query'), (None, 3, 'query'), ('字' * 501, 3, 'query'),
    ('LazyLLM', 0, 'max_results'), ('LazyLLM', 101, 'max_results'), ('LazyLLM', True, 'max_results'),
])
def test_context_search_rejects_invalid_inputs_before_dispatch(mock_http, query, limit, error):
    with mock_http(_unexpected_request), pytest.raises(ValueError, match=error):
        ContextSearch(api_key='fixture-key').search(query, max_results=limit)


@pytest.mark.parametrize('query', ['字', '字' * 500])
def test_context_search_accepts_trimmed_query_boundaries(mock_http, query):
    def respond(request):
        assert json.loads(request.content) == {'query': query, 'limit': 10}
        return httpx.Response(200, json={'results': []})

    with mock_http(respond):
        assert ContextSearch(api_key='fixture-key').search(f' \t{query}\n ') == []


@pytest.mark.parametrize('status, error', [(307, httpx.HTTPStatusError), (401, KeyAuthError),
                                           (429, httpx.HTTPStatusError)])
def test_context_search_keeps_native_error_behavior(mock_http, status, error):
    seen = []

    def respond(request):
        seen.append(str(request.url))
        return httpx.Response(status, headers={'Location': 'https://example.com/redirect'})

    search = ContextSearch(api_key='fixture-key')
    with mock_http(respond):
        assert search('LazyLLM') == []
        with pytest.raises(error):
            search('LazyLLM', raise_on_error=True)

    assert seen == ['https://api.context.dev/v1/search'] * 2


def test_context_search_rejects_malformed_response(mock_http):
    def respond(request):
        return httpx.Response(200, json={'results': 'invalid'})

    with mock_http(respond), pytest.raises(ValueError, match='results list'):
        ContextSearch(api_key='fixture-key').search('LazyLLM')


def test_context_search_content_is_preview_only(monkeypatch):
    monkeypatch.setattr(httpx, 'get', _unexpected_request)
    monkeypatch.setattr(httpx, 'request', _unexpected_request)
    search = SearchExport()
    item = {'url': 'https://example.com/redirect', 'title': 'Preview', 'snippet': 'Only the preview'}
    result = search.get_content(item, offset=10, limit=4)
    assert result['url'] == item['url']
    assert result['content'] == 'Only'
    assert result['extra']['content_read'] == {
        'content_type': 'search_preview', 'fallback': True, 'offset': None, 'limit': 4, 'truncated': True,
    }

    items = [item, {'url': 'https://example.com/absent'}]
    results = search.get_contents(items, offset=10, limit=3)
    assert [result['content'] for result in results] == ['On', '']
    assert [result['extra']['content_read']['fallback'] for result in results] == [True, True]
