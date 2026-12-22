import lazyllm

from lazyllm.module.llms.onlinemodule.supplier.worldrouter import WorldRouterChat


def test_worldrouter_chat_defaults_and_registration():
    module = WorldRouterChat(api_key='sk-worldrouter-test', stream=False)

    assert module.series == 'worldrouter'
    assert module._base_url == 'https://inference-api.worldrouter.ai/v1/'
    assert module._model_name == 'claude-opus-5-5:value-lite'
    assert lazyllm.online.chat.worldrouter is WorldRouterChat


def test_worldrouter_chat_accepts_catalog_model_ids():
    module = lazyllm.OnlineModule(
        model='claude-opus-5-5:value-lite',
        source='worldrouter',
        url='https://inference-api.worldrouter.ai/v1/',
        api_key='sk-worldrouter-test',
    )

    assert isinstance(module, WorldRouterChat)
    assert module._model_name == 'claude-opus-5-5:value-lite'
