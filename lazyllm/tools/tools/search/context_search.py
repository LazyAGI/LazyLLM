from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

from ...agent.toolsManager import fc_register
from .base import SearchBase, _make_content_result, _make_result


_API_KEY_ERROR = 'ContextSearch requires a single non-empty API key with visible ASCII characters only'


def _valid_api_key(key: Any) -> bool:
    return isinstance(key, str) and bool(key) and all(33 <= ord(char) <= 126 for char in key)


class ContextSearch(SearchBase):

    def __init__(self, api_key: Optional[str] = None, timeout: int = 30, source_name: str = 'context'):
        if api_key is not None and not _valid_api_key(api_key):
            raise ValueError(_API_KEY_ERROR)
        super().__init__(source_name=source_name, api_key=api_key, dynamic_auth=(api_key is None))
        self._timeout = timeout

    def _resolve_dynamic_token(self) -> str:
        key = super()._resolve_dynamic_token()
        # A list would activate CredentialMixin's cached key pool, which can outlive a config update.
        return key if _valid_api_key(key) else ''

    def _missing_dynamic_token_error(self) -> str:
        return _API_KEY_ERROR

    def _fetch_content_result(self, item: Dict[str, Any]) -> Dict[str, Any]:
        snippet = item.get('snippet')
        return _make_content_result(
            item, snippet if isinstance(snippet, str) else '', content_type='search_preview', fallback=True,
        )

    @fc_register(host_file='NONE')
    def search(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        query = query.strip() if isinstance(query, str) else ''
        if not 1 <= len(query) <= 500:
            raise ValueError('query must contain 1 to 500 characters after trimming whitespace')
        if type(max_results) is not int or not 1 <= max_results <= 100:
            raise ValueError('max_results must be an integer from 1 to 100')

        response = self._request(
            'POST', 'https://api.context.dev/v1/search',
            json={'query': query, 'limit': max_results}, timeout=self._timeout, follow_redirects=False,
        )
        data = response.json()
        if not isinstance(data, dict) or not isinstance(data.get('results'), list):
            raise ValueError('Context search response must contain a results list')

        results = []
        for item in data['results']:
            if not isinstance(item, dict):
                continue
            url = item.get('url')
            if not isinstance(url, str) or any(c.isspace() or ord(c) < 32 for c in url):
                continue
            try:
                parsed = urlsplit(url)
                if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username is not None:
                    continue
            except ValueError:
                continue
            title, description, published_at = (item.get(key) for key in ('title', 'description', 'published_at'))
            extra = {'published_at': published_at} if isinstance(published_at, str) and published_at else {}
            results.append(_make_result(
                title=title if isinstance(title, str) else '',
                url=url,
                snippet=description if isinstance(description, str) else '',
                source=self.source_name,
                **extra,
            ))
            if len(results) == max_results:
                break
        return results
