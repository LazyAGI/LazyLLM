from typing import Optional

from .openai import OpenAIChat


class WorldRouterChat(OpenAIChat):
    PROVIDER_NAME = 'worldrouter'
    TRAINABLE_MODEL_LIST = []

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 api_key: str = None, stream: bool = True, return_trace: bool = False,
                 skip_auth: bool = False, **kwargs):
        super().__init__(
            base_url=base_url or 'https://inference-api.worldrouter.ai/v1/',
            model=model or 'claude-opus-5-5:value-lite',
            api_key=api_key,
            stream=stream,
            return_trace=return_trace,
            skip_auth=skip_auth,
            **kwargs,
        )

    def _get_system_prompt(self):
        return 'You are a helpful assistant accessed through WorldRouter.'
