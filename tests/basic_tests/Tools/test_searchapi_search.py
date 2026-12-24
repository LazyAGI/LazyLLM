import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

import lazyllm
from lazyllm.common import KeyAuthError
from lazyllm.tools.tools.search import SearchApiSearch, SearchBase, searchapi_search

KEY = 'secret-test-key'
IMAGE = 'data:image/png;base64,iVBORw0KGgo='
GOTO = 'https://www.google.com/goto?url=CAES'


def _payload(rows, **extra):
    return {'search_metadata': {'status': 'Success'}, 'organic_results': rows, **extra}


def _row(index=1, **extra):
    return {'title': f'Title {index}', 'link': f'https://{index}.example', 'snippet': f'Snippet {index}', **extra}


@pytest.fixture
def serve(monkeypatch):
    calls = []

    def install(*answers):
        queue = list(answers)

        def fake_request(method, url, **kwargs):
            calls.append((method, url, kwargs))
            answer = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(answer, Exception):
                raise answer
            status, body = answer if isinstance(answer, tuple) else (200, answer)
            return httpx.Response(status, json=body, request=httpx.Request(method, url))

        monkeypatch.setattr(httpx, 'request', fake_request)
        monkeypatch.setattr(searchapi_search.time, 'sleep', lambda seconds: calls.append(('SLEEP', seconds, {})))
        return calls
    return install


def test_request_and_unified_results(serve):
    calls = serve(_payload([_row(1, date='2 days ago'), {'link': 'https://no-title.example'}, {'title': 'No link'}]))

    results = SearchApiSearch(api_key=KEY).search(
        'lazyllm', max_results=5, time_period='last_week', gl='cn', hl='zh-cn')

    method, url, kwargs = calls[0]
    assert (method, url) == ('GET', 'https://www.searchapi.io/api/v1/search')
    assert kwargs['params'] == {
        'engine': 'google', 'q': 'lazyllm', 'time_period': 'last_week', 'gl': 'cn', 'hl': 'zh-cn'}
    assert kwargs['headers']['Authorization'] == f'Bearer {KEY}'
    assert kwargs['timeout'] == 30
    assert results == [
        {'title': 'Title 1', 'url': 'https://1.example', 'snippet': 'Snippet 1', 'source': 'searchapi',
         'extra': {'date': '2 days ago'}},
        {'title': 'https://no-title.example', 'url': 'https://no-title.example', 'snippet': '',
         'source': 'searchapi'},
    ]


def test_optional_filters_are_left_out_and_max_results_is_capped(serve):
    calls = serve(_payload([_row(i) for i in range(12)]))
    provider = SearchApiSearch(api_key=KEY)

    assert len(provider.search('q', max_results=50)) == 10
    assert len(provider.search('q', max_results=3)) == 3
    assert calls[0][2]['params'] == {'engine': 'google', 'q': 'q'}


def test_no_image_data_reaches_the_results(serve):
    serve(_payload([_row(
        favicon=IMAGE, thumbnail=IMAGE, images=[IMAGE], rich_snippet={'top': {'icon': IMAGE}},
        sitelinks={'inline': [{'title': 'x', 'thumbnail': IMAGE}]},
    ), {'title': 'Image only', 'link': IMAGE}], knowledge_graph={'image': IMAGE}, inline_images=[{'original': IMAGE}]))

    results = SearchApiSearch(api_key=KEY).search('chocolate cake')

    assert 'data:image' not in json.dumps(results)
    assert results == [{'title': 'Title 1', 'url': 'https://1.example', 'snippet': 'Snippet 1', 'source': 'searchapi'}]


@pytest.mark.parametrize('body', [
    _payload([]),
    {'search_metadata': {'status': 'Success'}},
    {'search_metadata': {'status': 'Success'}, 'error': "Google didn't return any results."},
])
def test_empty_search_returns_no_results(serve, body):
    serve(body)
    assert SearchApiSearch(api_key=KEY).search('nothing') == []


@pytest.mark.parametrize('body, message', [
    (_payload([_row()], error='Something failed.'), 'Something failed.'),
    ({'search_metadata': {'status': 'Error'}, 'error': "Google didn't return any results."}, 'search failed'),
    ({'search_metadata': {}}, 'unexpected response'),
    ([], 'unexpected response'),
    (_payload([{'title': 'No link'}]), 'without a usable link'),
])
def test_failed_search_is_not_reported_as_empty(serve, body, message):
    serve(body)
    with pytest.raises(RuntimeError, match=message):
        SearchApiSearch(api_key=KEY).search('q')


@pytest.mark.parametrize('answer, error, message', [
    ((401, {'error': 'Invalid API key.'}), KeyAuthError, '401'),
    ((429, {'error': 'Too many requests.'}), httpx.HTTPStatusError, '429'),
    ((500, {}), httpx.HTTPStatusError, '500'),
    (httpx.ReadTimeout('timed out'), httpx.ReadTimeout, 'timed out'),
    (httpx.LocalProtocolError(f"Illegal header value b'Bearer {KEY}'"), ValueError, 'api_key'),
])
def test_request_errors_are_raised_without_the_key(serve, answer, error, message):
    serve(answer)
    provider = SearchApiSearch(api_key=KEY)
    with pytest.raises(error, match=message) as err:
        provider.search('q')
    assert KEY not in str(err.value)
    with pytest.raises(error):
        provider('q', raise_on_error=True)
    assert provider('q') == []


def test_key_from_dynamic_tool_auth(serve):
    calls = serve(_payload([]))
    provider = SearchApiSearch()
    with pytest.raises(ValueError, match='not configured'):
        provider.search('q')
    lazyllm.globals.config['dynamic_tool_auth'] = {'searchapi': 'dynamic-key'}
    try:
        provider.search('q')
    finally:
        lazyllm.globals.config['dynamic_tool_auth'] = {}
    assert calls[0][2]['headers']['Authorization'] == 'Bearer dynamic-key'


def test_concurrent_searches_do_not_mix(monkeypatch):
    def fake_request(method, url, **kwargs):
        query = kwargs['params']['q']
        return httpx.Response(200, json=_payload([_row(query)]), request=httpx.Request(method, url))
    monkeypatch.setattr(httpx, 'request', fake_request)
    provider = SearchApiSearch(api_key=KEY)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(provider.search, [f'q{i}' for i in range(20)]))
    assert [r[0]['title'] for r in results] == [f'Title q{i}' for i in range(20)]


def _redirect_search(serve, *answers):
    calls = serve(_payload([
        {'title': 'Docs', 'link': GOTO + '1', 'link_token': 'token-1', 'domain': 'docs.example', 'snippet': 's'},
        {'title': 'Video', 'link': GOTO + '2', 'link_token': 'token-2'},
    ]), *answers)
    provider = SearchApiSearch(api_key=KEY)
    return provider, provider.search('q'), calls


def test_redirect_links_name_the_destination_site(serve):
    _, results, calls = _redirect_search(serve)
    assert [r['title'] for r in results] == ['Docs (docs.example)', 'Video']
    assert [r['url'] for r in results] == [GOTO + '1', GOTO + '2']
    assert 'token-1' not in json.dumps(results)
    assert len(calls) == 1


def test_get_content_reads_the_page_behind_a_redirect(serve, monkeypatch):
    provider, results, calls = _redirect_search(
        serve, {'results': [{'id': 0, 'link_token': 'token-1'}], 'retry_after': 2},
        {'results': [{'id': 0, 'link': 'https://docs.example/page'}]})
    read = []
    monkeypatch.setattr(httpx, 'get', lambda url, **kwargs: read.append(url) or httpx.Response(
        200, text='<p>Page text</p>', request=httpx.Request('GET', url)))

    page = provider.get_content(results[0])

    assert read == ['https://docs.example/page']
    assert page['content'] == 'Page text'
    assert page['url'] == 'https://docs.example/page'
    assert page['title'] == 'Docs (docs.example)'
    assert [call[0] for call in calls] == ['GET', 'POST', 'SLEEP', 'POST']
    assert calls[1][2]['params'] == {'engine': 'google_resolve'}
    assert calls[1][2]['json'] == {'results': [{'id': 0, 'link_token': 'token-1'}]}
    assert calls[2][1] == 2


@pytest.mark.parametrize('answer, requests', [
    ({'results': [{'id': 0, 'link_token': 'token-1', 'error': 'Could not resolve.'}]}, 1),
    ({'results': [{'id': 0, 'link_token': 'token-1'}], 'retry_after': 1}, 2),
    ({'results': [{'id': 0, 'link': 'file:///etc/passwd'}]}, 1),
    ((500, {}), 1),
])
def test_unresolved_redirect_is_reported_as_unread(serve, monkeypatch, answer, requests):
    provider, results, calls = _redirect_search(serve, answer)
    monkeypatch.setattr(httpx, 'get', lambda *a, **k: pytest.fail('the redirect page must not be read as content'))

    page = provider.get_content(results[0])

    assert page['content'] == '' and page['url'] == GOTO + '1'
    assert page['extra']['content_read']['fallback'] is True
    assert [call[0] for call in calls].count('POST') == requests


def test_redirect_from_another_instance_is_reported_as_unread(serve):
    calls = serve(_payload([]))
    page = SearchApiSearch(api_key=KEY).get_content({'title': 't', 'url': GOTO})
    assert page['extra']['content_read']['fallback'] is True and calls == []


def test_direct_links_are_read_without_resolving(serve, monkeypatch):
    calls = serve(_payload([_row()]))
    provider = SearchApiSearch(api_key=KEY)
    item = provider.search('q')[0]
    monkeypatch.setattr(httpx, 'get', lambda url, **kwargs: httpx.Response(
        200, text='Direct', request=httpx.Request('GET', url)))
    assert provider.get_content(item)['content'] == 'Direct'
    assert len(calls) == 1


def test_remembered_redirects_are_bounded(serve, monkeypatch):
    monkeypatch.setattr(searchapi_search, '_MAX_REDIRECT_LINKS', 1)
    provider, _, _ = _redirect_search(serve)
    assert list(provider._redirect_tokens) == [GOTO + '2']


def test_searchapi_uses_shared_content_reader():
    assert SearchApiSearch.get_content is SearchBase.get_content
    assert SearchApiSearch.get_contents is SearchBase.get_contents
