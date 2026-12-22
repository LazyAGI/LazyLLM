from types import SimpleNamespace

import pytest

from lazyllm.tools.tools.search import SearchBase, TinyFishSearch
from lazyllm.tools.tools.search import tinyfish_search


def _capture(monkeypatch, provider, *payloads):
    calls = []
    responses = list(payloads)

    def fake_execute(method, url, **kwargs):
        calls.append((method, url, kwargs))
        payload = responses.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return SimpleNamespace(json=lambda: payload)

    monkeypatch.setattr(provider, '_http_execute', fake_execute)
    return calls


def _capture_warnings(monkeypatch):
    warnings = []
    monkeypatch.setattr(tinyfish_search, 'LOG', SimpleNamespace(warning=warnings.append))
    return warnings


def test_tinyfish_search_sends_query_and_filters_with_key_header(monkeypatch):
    provider = TinyFishSearch(api_key='test-key')
    calls = _capture(monkeypatch, provider, {'results': [
        {'position': 1, 'site_name': 'GitHub', 'title': 'A', 'url': 'https://github.com/a', 'snippet': 'short',
         'date': '2026-11-01'},
        {'position': 2, 'title': 'No URL', 'snippet': 'dropped'},
        {'position': 3, 'title': 'B', 'url': 'https://pypi.org/b', 'snippet': 'x' * 2000},
    ]})

    results = provider.search('lazyllm', max_results=3, include_domains=['github.com', 'pypi.org'],
                              location='US', language='en')

    method, url, kwargs = calls[0]
    assert method == 'GET'
    assert url == 'https://api.search.tinyfish.ai/'
    assert kwargs['params'] == {'query': 'lazyllm', 'include_domains': 'github.com,pypi.org',
                                'location': 'US', 'language': 'en'}
    assert kwargs['headers']['X-API-Key'] == 'test-key'
    assert kwargs['headers']['X-TF-Client-Name'] == 'lazyllm'
    assert [r['url'] for r in results] == ['https://github.com/a', 'https://pypi.org/b']
    assert results[0]['snippet'] == 'short'
    assert results[0]['source'] == 'tinyfish'
    assert results[0]['extra'] == {'site_name': 'GitHub', 'date': '2026-11-01'}
    assert results[1]['extra']['truncated'] is True


def test_tinyfish_search_drops_excluded_hosts_the_api_still_returns(monkeypatch):
    provider = TinyFishSearch(api_key='test-key')
    calls = _capture(monkeypatch, provider, {'results': [
        {'title': 'A', 'url': 'https://www.reddit.com/r/x', 'snippet': 's'},
        {'title': 'B', 'url': 'https://example.com/b', 'snippet': 's'},
    ]})

    results = provider.search('lazyllm', exclude_domains=['reddit.com'])

    assert calls[0][2]['params']['exclude_domains'] == 'reddit.com'
    assert [r['url'] for r in results] == ['https://example.com/b']


def test_tinyfish_search_caps_max_results_at_10(monkeypatch):
    provider = TinyFishSearch(api_key='test-key')
    payload = {'results': [{'title': str(i), 'url': f'https://{i}.example', 'snippet': 's'} for i in range(15)]}
    _capture(monkeypatch, provider, payload)

    assert len(provider.search('lazyllm', max_results=50)) == 10


def test_tinyfish_get_content_reads_the_rendered_page_through_fetch(monkeypatch):
    provider = TinyFishSearch(api_key='test-key')
    calls = _capture(monkeypatch, provider, {'results': [
        {'url': 'https://example.com/a', 'final_url': 'https://example.com/a', 'title': 'A', 'text': '# Page\n\nBody'},
    ], 'errors': []})
    item = {'title': 'A', 'url': 'https://example.com/a', 'snippet': 's', 'source': 'tinyfish'}

    result = provider.get_content(item)

    method, url, kwargs = calls[0]
    assert method == 'POST'
    assert url == 'https://api.fetch.tinyfish.ai/'
    assert kwargs['json'] == {'urls': ['https://example.com/a'], 'format': 'markdown', 'per_url_timeout_ms': 25000}
    assert kwargs['timeout'] == 30
    assert kwargs['headers']['X-API-Key'] == 'test-key'
    assert result['content'] == '# Page\n\nBody'
    assert result['extra']['content_read']['content_type'] == 'markdown'
    assert result['extra']['content_read']['fallback'] is False


def test_tinyfish_get_content_falls_back_when_fetch_cannot_read_the_page(monkeypatch):
    provider = TinyFishSearch(api_key='test-key')
    _capture(monkeypatch, provider, {'results': [], 'errors': [
        {'url': 'https://example.com/gone', 'error': 'page_not_found', 'status': 404},
    ]})
    fallback = []
    warnings = _capture_warnings(monkeypatch)
    monkeypatch.setattr(SearchBase, '_fetch_content_text', lambda self, item: fallback.append(item['url']) or '')

    result = provider.get_content({'title': 'Gone', 'url': 'https://example.com/gone', 'snippet': 's'})

    assert fallback == ['https://example.com/gone']
    assert result['content'] == ''
    assert result['extra']['content_read']['fallback'] is True
    assert len(warnings) == 1 and 'page_not_found' in warnings[0]


def test_tinyfish_get_content_falls_back_when_the_fetch_request_fails(monkeypatch):
    provider = TinyFishSearch(api_key='test-key')
    _capture(monkeypatch, provider, RuntimeError("Illegal header value b'test-key'"))
    monkeypatch.setattr(SearchBase, '_fetch_content_text', lambda self, item: 'plain text')
    warnings = _capture_warnings(monkeypatch)

    result = provider.get_content({'title': 'A', 'url': 'https://example.com/a', 'snippet': 's'})

    assert result['content'] == 'plain text'
    assert result['extra']['content_read']['content_type'] == 'webpage'
    assert len(warnings) == 1 and 'RuntimeError' in warnings[0]
    assert 'test-key' not in warnings[0]


@pytest.mark.parametrize(('timeout', 'expected_ms'), [(3, 1000), (60, 55000), (200, 110000)])
def test_tinyfish_get_content_keeps_the_page_timeout_in_the_fetch_range(monkeypatch, timeout, expected_ms):
    provider = TinyFishSearch(api_key='test-key', timeout=timeout)
    calls = _capture(monkeypatch, provider, {'results': [{'url': 'https://example.com/a', 'text': 'x'}]})

    provider.get_content({'title': 'A', 'url': 'https://example.com/a', 'snippet': 's'})

    assert calls[0][2]['json']['per_url_timeout_ms'] == expected_ms
