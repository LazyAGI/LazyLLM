from lazyllm.tools.agent.toolsManager import fc_register
from typing import Dict, Any, List, Optional

from lazyllm.thirdparty import web_router
from .base import SearchBase, _make_result


class WebRouterSearch(SearchBase):

    def __init__(self, provider: str = 'auto', api_key: Optional[str] = None,
                 timeout: int = 30, source_name: str = 'webrouter'):
        # The key is optional: without one WebRouter uses its keyless search backends.
        if api_key and provider == 'auto':
            raise ValueError('WebRouterSearch: pass a provider name (for example "brave") together with api_key')
        super().__init__(source_name=source_name, api_key=api_key or '', skip_auth=True)
        self._provider = provider
        self._timeout = timeout

    def _router(self):
        # use_environment=False keeps WebRouter from picking up (and billing) provider keys that happen to be
        # set in the process environment; only the key passed to this tool is forwarded.
        token = self._get_token()
        provider_config = {self._provider: {'api_key': token}} if token else {}
        return web_router.WebRouter(self._provider, use_environment=False, provider_config=provider_config)

    @fc_register(host_file='NONE')
    def search(self, query: str, max_results: int = 10) -> List[Dict[str, Any]]:
        with self._router() as router:
            resp = router.search(query, max_results=max_results, data_apis=False, timeout=self._timeout)
        out: List[Dict[str, Any]] = []
        for it in resp.results or []:
            if not it.url:
                continue
            extra = {'backend': resp.provider}
            if it.published_date:
                extra['published_date'] = str(it.published_date)
            out.append(_make_result(
                title=it.title or '',
                url=it.url,
                snippet=it.description or it.content or '',
                source=self.source_name,
                **extra,
            ))
        return out[:max_results]

    def _fetch_content_text(self, item: Dict[str, Any]) -> str:
        # WebRouter extract renders the page as markdown and falls back across its backends; if it returns
        # nothing, the shared plain HTTP reader is tried before giving up.
        url = item.get('url') or item.get('link') or ''
        if not url:
            return ''
        try:
            with self._router() as router:
                resp = router.extract(url, format='markdown', data_apis=False, timeout=self._timeout)
            content = next((doc.content for doc in resp.documents or [] if doc.content), '')
        except Exception:
            content = ''
        return content or super()._fetch_content_text(item)
