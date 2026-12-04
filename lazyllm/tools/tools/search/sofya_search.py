from lazyllm.tools.agent.toolsManager import fc_register
from typing import Dict, Any, List, Optional

from lazyllm.common import BearerTokenStrategy
from .base import SearchBase, _make_result


class SofyaSearch(SearchBase):

    def __init__(self, api_key: Optional[str] = None,
                 base_url: str = 'https://sofya.co',
                 timeout: int = 30, source_name: str = 'sofya'):
        super().__init__(
            source_name=source_name, api_key=api_key,
            auth_strategy=BearerTokenStrategy(),
            dynamic_auth=(api_key is None),
        )
        self._base_url = base_url.rstrip('/')
        self._timeout = timeout

    @fc_register(host_file='NONE')
    def search(self, query: str,
               max_results: int = 10,
               search_depth: str = 'snippets',
               topic: str = 'general',
               freshness: Optional[str] = None,
               include_domains: Optional[List[str]] = None,
               exclude_domains: Optional[List[str]] = None,
               include_answer: bool = False,
               ) -> List[Dict[str, Any]]:
        # Sofya returns at most 20 results per request.
        max_results = max(1, min(20, max_results))
        body: Dict[str, Any] = {
            'query': query,
            'max_results': max_results,
            'search_depth': search_depth,
            'topic': topic,
            'include_answer': include_answer,
        }
        # Optional filters are left out when unset so the API applies its own defaults.
        if freshness:
            body['freshness'] = freshness
        if include_domains:
            body['include_domains'] = include_domains
        if exclude_domains:
            body['exclude_domains'] = exclude_domains

        resp = self._request('POST', f'{self._base_url}/v1/search', json=body, timeout=self._timeout)
        data = resp.json()
        out: List[Dict[str, Any]] = []
        for it in data.get('results') or []:
            url = it.get('url') or ''
            if not url:
                continue
            extra = {}
            if it.get('published_date'):
                extra['published_date'] = it['published_date']
            # With search_depth='basic', content is the page text and description the short snippet.
            if it.get('fetched') and it.get('content'):
                extra['content'] = it['content']
            out.append(_make_result(
                title=it.get('title') or '',
                url=url,
                snippet=it.get('description') or it.get('content') or '',
                source=self.source_name,
                **extra,
            ))
        out = out[:max_results]
        answer = data.get('answer')
        if answer:
            out.append(_make_result(title='summary', url='', snippet=answer, source=self.source_name))
        return out
