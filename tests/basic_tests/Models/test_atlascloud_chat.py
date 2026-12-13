import lazyllm
from lazyllm.module.llms.onlinemodule.supplier.atlascloud import AtlasCloudChat


def test_atlascloud_is_registered_with_a_served_default_model():
    chat = lazyllm.OnlineChatModule(source='atlascloud', api_key='test-key')
    assert isinstance(chat, AtlasCloudChat)
    assert chat._model_name == 'deepseek-ai/deepseek-v4-flash'
    assert chat._base_url == 'https://api.atlascloud.ai/v1/'


def test_atlascloud_keeps_explicit_model_and_base_url():
    chat = AtlasCloudChat(base_url='https://gateway.example.com/v1/', model='qwen/qwen3.6-plus', api_key='test-key')
    assert chat._model_name == 'qwen/qwen3.6-plus'
    assert chat._base_url == 'https://gateway.example.com/v1/'
