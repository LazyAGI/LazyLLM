from typing import Optional

from .openai import OpenAIChat
from .openai_responses import OpenAIResponsesChat


class XinduChat(OpenAIResponsesChat):
    PROVIDER_NAME = 'xindu'
    TRAINABLE_MODEL_LIST = []
    RESPONSES_MODEL = 'gpt-6.3-astra'

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 api_key: str = None, stream: bool = True, return_trace: bool = False, **kwargs):
        super().__init__(base_url=base_url or 'https://xindu.xyz/v1', model=model or self.RESPONSES_MODEL,
                         api_key=api_key, stream=stream, return_trace=return_trace, **kwargs)

    def _get_system_prompt(self):
        return None

    def _get_header(self, api_key):
        key = (api_key or '').strip()
        if not key:
            raise ValueError('Xindu requires an API key')
        return super()._get_header(key)

    @classmethod
    def _transport(cls, model):
        return OpenAIResponsesChat if model == cls.RESPONSES_MODEL else OpenAIChat

    def _get_chat_url(self, url):
        return self._transport(self._model_name)._get_chat_url(self, url)

    def _prepare_request_data(self, data):
        return self._transport(data['model'])._prepare_request_data(self, data)

    def _forward_impl(self, data, *, runtime_url, **kwargs):
        transport = self._transport(data['model'])
        # A per-call model override can change the protocol without changing the saved supplier.
        if data['model'] != self._model_name:
            runtime_url = transport._get_chat_url(self, runtime_url)
        return transport._forward_impl(self, data, runtime_url=runtime_url, **kwargs)
