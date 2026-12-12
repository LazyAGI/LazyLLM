from types import SimpleNamespace

from lazyllm.tools.tools.search import KeenableSearch, SearchBase


def _capture(monkeypatch, provider, payload):
    calls = []

    def fake_execute(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return SimpleNamespace(json=lambda: payload)

    monkeypatch.setattr(provider, '_http_execute', fake_execute)
    return calls


def test_keenable_uses_public_endpoint_without_key(monkeypatch):
    provider = KeenableSearch()
    calls = _capture(monkeypatch, provider, {'results': [
        {'title': 'A', 'url': 'https://a.example', 'description': '', 'snippet': 'short'},
        {'title': 'No URL', 'description': 'dropped'},
        {'title': 'B', 'url': 'https://b.example', 'snippet': 'x' * 2000},
    ]})

    results = provider.search('lazyllm', max_results=3)

    method, url, kwargs = calls[0]
    assert method == 'POST'
    assert url == 'https://api.keenable.ai/v1/search/public'
    assert kwargs['json'] == {'query': 'lazyllm', 'max_results': 3}
    assert kwargs['headers']['X-Keenable-Title'] == 'LazyLLM'
    assert 'X-API-Key' not in kwargs['headers']
    assert [r['url'] for r in results] == ['https://a.example', 'https://b.example']
    assert results[0]['snippet'] == 'short'
    assert results[0]['source'] == 'keenable'
    assert results[1]['extra']['truncated'] is True


def test_keenable_uses_keyed_endpoint_with_key(monkeypatch):
    provider = KeenableSearch(api_key='test-key')
    calls = _capture(monkeypatch, provider, {'results': []})

    provider.search('lazyllm')

    _, url, kwargs = calls[0]
    assert url == 'https://api.keenable.ai/v1/search'
    assert kwargs['headers']['X-API-Key'] == 'test-key'


def test_keenable_uses_shared_content_reader():
    assert KeenableSearch.get_content is SearchBase.get_content


def test_keenable_caps_max_results_at_50(monkeypatch):
    provider = KeenableSearch()
    payload = {'results': [{'title': str(i), 'url': f'https://{i}.example', 'snippet': 's'} for i in range(60)]}
    calls = _capture(monkeypatch, provider, payload)

    results = provider.search('lazyllm', max_results=51)

    assert calls[0][2]['json']['max_results'] == 50
    assert len(results) == 50


def test_keenable_body_has_no_objective_unless_given(monkeypatch):
    provider = KeenableSearch()
    calls = _capture(monkeypatch, provider, {'results': []})

    provider.search('lazyllm')
    provider.search('lazyllm', objective='')
    provider.search('lazyllm', objective='  \n ')

    assert [c[2]['json'] for c in calls] == [{'query': 'lazyllm', 'max_results': 10}] * 3


def test_keenable_forwards_trimmed_and_capped_objective(monkeypatch):
    provider = KeenableSearch()
    calls = _capture(monkeypatch, provider, {'results': []})

    provider.search('lazyllm', objective='  Find the 2026 filing deadline for Queensland sole traders.  ')
    provider.search('lazyllm', objective='é' * 1500)

    first, second = (c[2]['json'] for c in calls)
    assert first == {
        'query': 'lazyllm', 'max_results': 10,
        'objective': 'Find the 2026 filing deadline for Queensland sole traders.'}
    assert len(second['objective']) == 1000


def test_objective_is_offered_by_the_keenable_tool_only():
    import inspect
    from lazyllm.tools.tools import search as search_pkg

    assert 'objective' in inspect.signature(KeenableSearch.search).parameters
    others = [cls for name, cls in vars(search_pkg).items()
              if inspect.isclass(cls) and issubclass(cls, SearchBase) and cls not in (SearchBase, KeenableSearch)]
    assert others
    for cls in others:
        assert 'objective' not in inspect.signature(cls.search).parameters, cls.__name__
