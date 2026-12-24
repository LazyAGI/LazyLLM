import time
from collections import OrderedDict
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse

from lazyllm.common import BearerTokenStrategy
from lazyllm.thirdparty import httpx
from lazyllm.tools.agent.toolsManager import fc_register

from .base import SearchBase, _make_content_result, _make_result


_NO_RESULTS_ERROR = "didn't return any results"
# Links remembered per provider, so that get_content can open the page behind a redirect link.
_MAX_REDIRECT_LINKS = 1000
_MAX_RESOLVE_ROUNDS = 2
_MAX_RESOLVE_WAIT = 10


def _is_google_redirect(url: str) -> bool:
    parsed = urlparse(url)
    host = parsed.hostname or ''
    return parsed.path == '/goto' and (host == 'google.com' or host.endswith('.google.com'))


def _is_web_url(url: Any) -> bool:
    return isinstance(url, str) and url.startswith(('http://', 'https://'))


class SearchApiSearch(SearchBase):

    def __init__(self, api_key: Optional[str] = None,
                 base_url: str = 'https://www.searchapi.io/api/v1',
                 timeout: int = 30, source_name: str = 'searchapi'):
        super().__init__(
            source_name=source_name, api_key=api_key,
            auth_strategy=BearerTokenStrategy(),
            dynamic_auth=(api_key is None),
        )
        self._base_url = base_url.rstrip('/')
        self._timeout = timeout
        self._redirect_tokens: 'OrderedDict[str, str]' = OrderedDict()

    def _http_execute(self, method: str, url: str, **kwargs) -> Any:
        try:
            return super()._http_execute(method, url, **kwargs)
        except (httpx.LocalProtocolError, UnicodeEncodeError):
            # The original error quotes the Authorization header, and with it the key.
            raise ValueError('SearchApi api_key contains characters that are not valid in an HTTP header') from None

    @fc_register(host_file='NONE')
    def search(self, query: str, max_results: int = 10, time_period: Optional[str] = None,
               gl: Optional[str] = None, hl: Optional[str] = None) -> List[Dict[str, Any]]:
        # A Google result page has at most 10 organic results.
        max_results = max(1, min(10, max_results))
        params = {'engine': 'google', 'q': query, 'time_period': time_period, 'gl': gl, 'hl': hl}
        resp = self._request(
            'GET', f'{self._base_url}/search',
            params={k: v for k, v in params.items() if v},
            timeout=self._timeout,
        )
        rows = self._organic_results(resp.json())
        results = [self._parse_row(row) for row in rows if isinstance(row, dict) and _is_web_url(row.get('link'))]
        if rows and not results:
            raise RuntimeError('SearchApi returned organic results without a usable link')
        return results[:max_results]

    @staticmethod
    def _organic_results(data: Any) -> List[Any]:
        # An error must not look like an empty search: only a successful response can mean "no results".
        if not isinstance(data, dict):
            raise RuntimeError('SearchApi returned an unexpected response')
        metadata = data.get('search_metadata')
        success = isinstance(metadata, dict) and metadata.get('status') == 'Success'
        error = data.get('error')
        if error:
            if success and _NO_RESULTS_ERROR in str(error):
                return []
            raise RuntimeError(f'SearchApi search failed: {error}')
        rows = data.get('organic_results')
        if isinstance(rows, list):
            return rows
        if rows is None and success:
            return []
        raise RuntimeError('SearchApi returned an unexpected response')

    def _parse_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        # Rows also carry base64 favicons and thumbnails, so only the text fields are copied.
        url = row['link']
        title = row.get('title') or url
        if _is_google_redirect(url):
            # The link hides the destination, so the title names the site.
            if row.get('domain'):
                title = f'{title} ({row["domain"]})'
            if row.get('link_token'):
                self._remember_redirect(url, row['link_token'])
        extra = {'date': row['date']} if isinstance(row.get('date'), str) and row['date'] else {}
        return _make_result(title=title, url=url, snippet=row.get('snippet') or '', source=self.source_name, **extra)

    def _remember_redirect(self, url: str, token: str) -> None:
        self._redirect_tokens[url] = token
        while len(self._redirect_tokens) > _MAX_REDIRECT_LINKS:
            self._redirect_tokens.popitem(last=False)

    def _resolve_redirect(self, url: str) -> str:
        token = self._redirect_tokens.get(url)
        if not token:
            return ''
        for attempt in range(_MAX_RESOLVE_ROUNDS):
            resp = self._request(
                'POST', f'{self._base_url}/search',
                params={'engine': 'google_resolve'},
                json={'results': [{'id': 0, 'link_token': token}]},
                timeout=self._timeout,
            )
            data = resp.json()
            row = (data.get('results') or [{}])[0]
            # A row that still has its token was not resolved: with an error it never will be,
            # without one it is only not ready yet.
            if not row.get('link_token'):
                link = row.get('link')
                return link if _is_web_url(link) and not _is_google_redirect(link) else ''
            if row.get('error'):
                return ''
            if attempt + 1 < _MAX_RESOLVE_ROUNDS:
                time.sleep(min(_MAX_RESOLVE_WAIT, max(0, data.get('retry_after') or 1)))
        return ''

    def _fetch_content_result(self, item: Dict[str, Any]) -> Dict[str, Any]:
        url = item.get('url') or item.get('link') or ''
        if _is_google_redirect(url):
            try:
                url = self._resolve_redirect(url)
            except Exception:
                url = ''
            if not url:
                # Fetching the redirect itself returns a Google page, not the content of the result.
                return _make_content_result(item, '', content_type='webpage', fallback=True)
            item = {**item, 'url': url}
        return super()._fetch_content_result(item)
