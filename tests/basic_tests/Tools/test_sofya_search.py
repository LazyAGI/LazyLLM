from types import SimpleNamespace

from lazyllm.tools.tools.search import SofyaSearch, SearchBase


def _capture(monkeypatch, provider, payload):
    calls = []

    def fake_execute(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return SimpleNamespace(json=lambda: payload)

    monkeypatch.setattr(provider, '_http_execute', fake_execute)
    return calls


def test_sofya_request_and_result_mapping(monkeypatch):
    provider = SofyaSearch(api_key='test-key')
    calls = _capture(monkeypatch, provider, {'results': [
        {'title': 'A', 'url': 'https://a.example', 'content': 'short', 'published_date': '2026-11-30'},
        {'title': 'No URL', 'content': 'dropped'},
        {'title': 'B', 'url': 'https://b.example', 'content': 'x' * 2000},
    ]})

    results = provider.search('lazyllm', max_results=3)

    method, url, kwargs = calls[0]
    assert method == 'POST'
    assert url == 'https://sofya.co/v1/search'
    assert kwargs['headers']['Authorization'] == 'Bearer test-key'
    assert kwargs['json'] == {
        'query': 'lazyllm', 'max_results': 3, 'search_depth': 'snippets',
        'topic': 'general', 'include_answer': False,
    }
    assert [r['url'] for r in results] == ['https://a.example', 'https://b.example']
    assert results[0]['snippet'] == 'short'
    assert results[0]['source'] == 'sofya'
    assert results[0]['extra']['published_date'] == '2026-11-30'
    assert results[1]['extra']['truncated'] is True


def test_sofya_sends_filters_only_when_set(monkeypatch):
    provider = SofyaSearch(api_key='test-key')
    calls = _capture(monkeypatch, provider, {'results': []})

    provider.search('ai chips', topic='news', freshness='week',
                    include_domains=['reuters.com'], exclude_domains=['pinterest.com'])

    body = calls[0][2]['json']
    assert body['topic'] == 'news'
    assert body['freshness'] == 'week'
    assert body['include_domains'] == ['reuters.com']
    assert body['exclude_domains'] == ['pinterest.com']


def test_sofya_basic_depth_keeps_page_text_and_answer(monkeypatch):
    provider = SofyaSearch(api_key='test-key')
    _capture(monkeypatch, provider, {'answer': 'The answer.', 'results': [
        {'title': 'A', 'url': 'https://a.example', 'description': 'the snippet',
         'content': 'the page text', 'fetched': True},
    ]})

    results = provider.search('lazyllm', search_depth='basic', include_answer=True)

    assert results[0]['snippet'] == 'the snippet'
    assert results[0]['extra']['content'] == 'the page text'
    assert results[-1]['title'] == 'summary'
    assert results[-1]['snippet'] == 'The answer.'


def test_sofya_clamps_max_results(monkeypatch):
    provider = SofyaSearch(api_key='test-key')
    payload = {'results': [{'title': str(i), 'url': f'https://{i}.example', 'content': 's'} for i in range(30)]}
    calls = _capture(monkeypatch, provider, payload)

    results = provider.search('lazyllm', max_results=50)

    assert calls[0][2]['json']['max_results'] == 20
    assert len(results) == 20


def test_sofya_uses_shared_content_reader():
    assert SofyaSearch.get_content is SearchBase.get_content
