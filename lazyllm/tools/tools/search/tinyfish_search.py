from lazyllm.tools.agent.toolsManager import fc_register
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse

from lazyllm.common import ApiKeyHeaderStrategy, LOG
from .base import SearchBase, _make_content_result, _make_result


class TinyFishSearch(SearchBase):

    def __init__(self, api_key: Optional[str] = None,
                 base_url: str = 'https://api.search.tinyfish.ai',
                 fetch_url: str = 'https://api.fetch.tinyfish.ai',
                 timeout: int = 30, source_name: str = 'tinyfish'):
        super().__init__(
            source_name=source_name, api_key=api_key,
            auth_strategy=ApiKeyHeaderStrategy('X-API-Key'),
            dynamic_auth=(api_key is None),
        )
        self._base_url = base_url.rstrip('/')
        self._fetch_url = fetch_url.rstrip('/')
        self._timeout = timeout

    @fc_register(host_file='NONE')
    def search(self, query: str, max_results: int = 10,
               include_domains: Optional[List[str]] = None,
               exclude_domains: Optional[List[str]] = None,
               location: Optional[str] = None,
               language: Optional[str] = None,
               ) -> List[Dict[str, Any]]:
        # One TinyFish search returns at most 10 results.
        max_results = max(1, min(10, max_results))
        params: Dict[str, Any] = {'query': query}
        if include_domains:
            params['include_domains'] = ','.join(include_domains)
        if exclude_domains:
            params['exclude_domains'] = ','.join(exclude_domains)
        if location:
            params['location'] = location
        if language:
            params['language'] = language
        resp = self._request('GET', f'{self._base_url}/', params=params,
                             headers={'X-TF-Client-Name': 'lazyllm'}, timeout=self._timeout)
        data = resp.json()
        excluded = [d.lower() for d in exclude_domains or []]
        out: List[Dict[str, Any]] = []
        for it in data.get('results') or []:
            url = it.get('url') or ''
            if not url or _host_in(url, excluded):
                continue
            extra = {k: it[k] for k in ('site_name', 'date') if it.get(k)}
            out.append(_make_result(
                title=it.get('title') or '',
                url=url,
                snippet=it.get('snippet') or '',
                source=self.source_name,
                **extra,
            ))
        return out[:max_results]

    def _fetch_content_result(self, item: Dict[str, Any]) -> Dict[str, Any]:
        # TinyFish Fetch renders pages that need JavaScript in a browser, so they come back with their text.
        url = item.get('url') or item.get('link') or ''
        if not url:
            return super()._fetch_content_result(item)
        # Fetch allows 1-110 seconds per URL; stop before the client timeout so its own error comes back.
        url_timeout = min(110, max(1, self._timeout - 5))
        body = {'urls': [url], 'format': 'markdown', 'per_url_timeout_ms': int(url_timeout * 1000)}
        try:
            resp = self._request('POST', f'{self._fetch_url}/', json=body,
                                 headers={'X-TF-Client-Name': 'lazyllm'}, timeout=self._timeout)
            data = resp.json()
            pages, errors = data.get('results') or [], data.get('errors') or []
        except Exception as err:
            # Only the type and status: some transport errors quote the request headers, which hold the key.
            status = getattr(getattr(err, 'response', None), 'status_code', None)
            detail = f'{type(err).__name__} {status}' if status else type(err).__name__
            LOG.warning(f'TinyFish Fetch failed, reading the page directly: {detail}')
            return super()._fetch_content_result(item)
        content = (pages[0].get('text') or '') if pages and isinstance(pages[0], dict) else ''
        if not content:
            reason = errors[0].get('error') if errors and isinstance(errors[0], dict) else 'no text returned'
            LOG.warning(f'TinyFish Fetch could not read {url} ({reason}), reading the page directly')
            return super()._fetch_content_result(item)
        return _make_content_result(item, content, content_type='markdown')


def _host_in(url: str, domains: List[str]) -> bool:
    if not domains:
        return False
    host = (urlparse(url).hostname or '').lower()
    return any(host == d or host.endswith('.' + d) for d in domains)
