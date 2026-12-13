from types import SimpleNamespace

import pytest

from lazyllm.tools.tools.search import WebRouterSearch, SearchBase
from lazyllm.tools.tools.search import web_router_search


class _FakeRouter:
    def __init__(self, calls, search_resp=None, extract_resp=None, extract_error=None):
        self._calls = calls
        self._search_resp = search_resp
        self._extract_resp = extract_resp
        self._extract_error = extract_error

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def search(self, query, **kwargs):
        self._calls.append(('search', query, kwargs))
        return self._search_resp

    def extract(self, url, **kwargs):
        self._calls.append(('extract', url, kwargs))
        if self._extract_error:
            raise self._extract_error
        return self._extract_resp


def _patch_router(monkeypatch, **responses):
    calls = []

    def fake_router_cls(provider, **kwargs):
        calls.append(('init', provider, kwargs))
        return _FakeRouter(calls, **responses)

    monkeypatch.setattr(web_router_search, 'web_router', SimpleNamespace(WebRouter=fake_router_cls))
    return calls


def _hit(title, url, description='', content='', published_date=None):
    return SimpleNamespace(title=title, url=url, description=description, content=content,
                           published_date=published_date)


def test_webrouter_search_is_keyless_and_ignores_environment(monkeypatch):
    monkeypatch.setenv('BRAVE_API_KEY', 'env-key-must-not-be-used')
    calls = _patch_router(monkeypatch, search_resp=SimpleNamespace(provider='nimble', results=[
        _hit('A', 'https://a.example', description='short', published_date='2026-11-01'),
        _hit('No URL', ''),
        _hit('B', 'https://b.example', content='x' * 2000),
    ]))
    provider = WebRouterSearch()

    results = provider.search('lazyllm', max_results=3)

    assert calls[0] == ('init', 'auto', {'use_environment': False, 'provider_config': {}})
    _, query, kwargs = calls[1]
    assert query == 'lazyllm'
    assert kwargs['max_results'] == 3
    assert kwargs['data_apis'] is False
    assert [r['url'] for r in results] == ['https://a.example', 'https://b.example']
    assert results[0]['snippet'] == 'short'
    assert results[0]['source'] == 'webrouter'
    assert results[0]['extra'] == {'backend': 'nimble', 'published_date': '2026-11-01'}
    assert results[1]['extra']['truncated'] is True


def test_webrouter_forwards_only_the_explicit_key(monkeypatch):
    calls = _patch_router(monkeypatch, search_resp=SimpleNamespace(provider='brave', results=[]))
    provider = WebRouterSearch(provider='brave', api_key='test-key')

    assert provider.search('lazyllm') == []
    assert calls[0] == ('init', 'brave', {'use_environment': False,
                                          'provider_config': {'brave': {'api_key': 'test-key'}}})


def test_webrouter_key_requires_named_provider():
    with pytest.raises(ValueError):
        WebRouterSearch(api_key='test-key')


def test_webrouter_get_content_uses_extract(monkeypatch):
    calls = _patch_router(monkeypatch, extract_resp=SimpleNamespace(
        documents=[SimpleNamespace(content='# Title\n\nBody text')]))
    provider = WebRouterSearch()

    result = provider.get_content({'title': 'A', 'url': 'https://a.example', 'snippet': 's'})

    assert calls[1][0:2] == ('extract', 'https://a.example')
    assert calls[1][2]['format'] == 'markdown'
    assert result['content'] == '# Title\n\nBody text'
    assert result['extra']['content_read']['fallback'] is False


def test_webrouter_get_content_falls_back_to_shared_reader(monkeypatch):
    _patch_router(monkeypatch, extract_error=RuntimeError('all backends failed'))
    monkeypatch.setattr(SearchBase, '_fetch_content_text', lambda self, item: 'plain text')
    provider = WebRouterSearch()

    result = provider.get_content({'title': 'A', 'url': 'https://a.example'})

    assert result['content'] == 'plain text'
