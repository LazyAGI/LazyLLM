import json
import hashlib
from copy import deepcopy
from typing import Any, Dict, List, Optional, Union
from urllib.parse import urljoin
from ..base import OnlineChatModuleBase, ModelFailureCode
from ..base.protocol_ir import _PROVIDER_ITEMS


class ClaudeChat(OnlineChatModuleBase):
    # Anthropic native Messages API (/v1/messages).
    # Differs from OpenAI: x-api-key header, system as top-level field,
    # max_tokens required, and SSE event types for streaming.

    _ANTHROPIC_VERSION = '2023-06-01'
    _DEFAULT_MAX_TOKENS = 4096
    _message_format = 'anthropic'
    PROVIDER_NAME = 'anthropic'
    RESPONSE_PROFILE = OnlineChatModuleBase.RESPONSE_PROFILE.extend(type_map={
        'authentication_error': ModelFailureCode.AUTHENTICATION_FAILED,
        'permission_error': ModelFailureCode.PERMISSION_DENIED,
        'not_found_error': ModelFailureCode.NOT_FOUND,
        'rate_limit_error': ModelFailureCode.RATE_LIMITED,
        'overloaded_error': ModelFailureCode.PROVIDER_OVERLOADED,
        'api_error': ModelFailureCode.PROVIDER_INTERNAL_ERROR,
    })
    _FINISH_REASONS = {'end_turn': 'stop', 'stop_sequence': 'stop', 'tool_use': 'tool_calls',
                       'max_tokens': 'length', 'refusal': 'content_filter'}

    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None,
                 api_key: str = None, stream: bool = True, return_trace: bool = False, **kwargs):
        base_url = base_url or 'https://api.anthropic.com/v1/'
        model = model or 'claude-3-5-sonnet-20241022'
        super().__init__(api_key=api_key or self._default_api_key(),
                         base_url=base_url, model_name=model, stream=stream,
                         return_trace=return_trace, **kwargs)

    def _get_system_prompt(self):
        return 'You are Claude, an AI assistant made by Anthropic. You are helpful, harmless, and honest.'

    def _get_chat_url(self, url):
        if url.rstrip('/').endswith('v1/messages'):
            return url
        base = url.rstrip('/')
        if base.endswith('/v1'):
            return base + '/messages'
        return urljoin(url if url.endswith('/') else url + '/', 'v1/messages')

    @staticmethod
    def _get_header(api_key: str) -> dict:
        header = {'Content-Type': 'application/json',
                  'anthropic-version': ClaudeChat._ANTHROPIC_VERSION}
        if api_key:
            header['x-api-key'] = api_key
        return header

    @staticmethod
    def _convert_tools(tools: List[Dict]) -> List[Dict]:
        # Convert OpenAI-format tools to Anthropic format.
        # OpenAI: [{"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}]
        # Anthropic: [{"name": ..., "description": ..., "input_schema": {...}}]
        result = []
        for tool in tools:
            fn = tool.get('function', tool)
            result.append({
                'name': fn['name'],
                'description': fn.get('description', ''),
                'input_schema': fn.get('parameters', fn.get('input_schema', {'type': 'object', 'properties': {}})),
            })
        return result

    def _output_token_key(self, data):
        return 'max_tokens'

    def _format_vl_chat_image_url(self, image_url, mime):
        source = ({'type': 'url', 'url': image_url} if image_url.startswith(('http://', 'https://')) else
                  {'type': 'base64', 'media_type': mime, 'data': image_url})
        return [{'type': 'image', 'source': source}]

    @staticmethod
    def _digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    @classmethod
    def _visible_digest(cls, message):
        calls = []
        for call in message.get('tool_calls', []):
            fn = call['function']
            arguments = fn.get('arguments') or {}
            calls.append({'id': call['id'], 'name': fn['name'],
                          'arguments': json.loads(arguments) if isinstance(arguments, str) else arguments})
        return cls._digest({'role': message.get('role'), 'content': message.get('content') or '', 'calls': calls})

    @classmethod
    def _prefix_digest(cls, request, messages, context):
        return cls._digest({'request': {**request, 'messages': messages}, 'context': context})

    def _finalize_response_message(self, message, request, context):
        extension = message.get(_PROVIDER_ITEMS)
        if extension and extension.get('protocol') == 'anthropic':
            extension['prefix_digest'] = self._prefix_digest(request, request.get('messages', []), context)
            extension['visible_digest'] = self._visible_digest(message)
            extension['native_digest'] = self._digest(extension['content'])
        return message

    def _normalize_message_images(self, message):
        content = message.get('content')
        if not isinstance(content, list):
            return message
        blocks = []
        for block in content:
            if not isinstance(block, dict) or block.get('type') != 'image_url':
                blocks.append(block)
                continue
            image = block.get('image_url')
            url = image.get('url') if isinstance(image, dict) else None
            if isinstance(url, str) and url.startswith(('http://', 'https://')):
                blocks.extend(self._format_vl_chat_image_url(url, None))
                continue
            if isinstance(url, str):
                metadata, separator, data = url.partition(',')
                if separator and data and metadata.startswith('data:image/') and metadata.endswith(';base64'):
                    blocks.extend(self._format_vl_chat_image_url(data, metadata[5:-7]))
                    continue
            raise ValueError('Claude image_url content must contain an HTTP URL or a base64 image data URL')
        return {**message, 'content': blocks}

    def _prepare_request_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return self._prepare_request_data_with_context(data, None)

    def _prepare_request_data_with_context(self, data, context):
        data = dict(data)
        data.setdefault('max_tokens', self._DEFAULT_MAX_TOKENS)
        if data.get('tools'):
            data['tools'] = self._convert_tools(data['tools'])
        resets = []

        def restore(message, prefix):
            extension = message.get(_PROVIDER_ITEMS) or {}
            if extension.get('protocol') != 'anthropic':
                return None
            if (extension.get('prefix_digest') == self._prefix_digest(data, prefix, context)
                    and extension.get('visible_digest') == self._visible_digest(message)
                    and extension.get('native_digest') == self._digest(extension.get('content'))):
                return deepcopy(extension['content'])
            resets.append(True)
            return None
        if data.get('messages'):
            messages = [self._normalize_message_images(message) for message in data['messages']]
            data['messages'] = self._messages_with_tool_blocks(messages, restore)
        if resets:
            import lazyllm
            lazyllm.LOG.info(f'Claude reasoning continuity reset for {len(resets)} changed message prefixes')
        return data

    @staticmethod
    def _messages_with_tool_blocks(messages: List[Dict], restore=None) -> List[Dict]:
        result = []
        previous_role = ''
        for msg in messages:
            role = msg['role']
            content = msg.get('content') or ''
            native = restore(msg, result) if restore is not None and role == 'assistant' else None
            if native is not None:
                result.append({'role': role, 'content': native})
            elif role == 'tool':
                block = {'type': 'tool_result', 'tool_use_id': msg['tool_call_id'], 'content': content}
                if previous_role == 'tool':
                    result[-1]['content'].append(block)
                else:
                    result.append({'role': 'user', 'content': [block]})
            elif role == 'assistant' and msg.get('tool_calls'):
                blocks = list(content) if isinstance(content, list) else (
                    [{'type': 'text', 'text': content}] if content else [])
                for call in msg['tool_calls']:
                    fn = call['function']
                    arguments = fn.get('arguments') or {}
                    blocks.append({'type': 'tool_use', 'id': call['id'], 'name': fn['name'],
                                   'input': json.loads(arguments) if isinstance(arguments, str) else arguments})
                result.append({'role': role, 'content': blocks})
            else:
                result.append({k: v for k, v in msg.items() if k != _PROVIDER_ITEMS})
            previous_role = role
        return result

    def _convert_msg_format(self, msg: Dict[str, Any]):
        converted = self._convert_visible_message(msg)
        if msg.get('type') in {'message', 'message_start', 'message_delta', 'message_stop',
                               'content_block_start', 'content_block_delta', 'content_block_stop'}:
            converted = converted or {'choices': [{'delta': {'role': 'assistant', 'content': ''}}]}
            converted['_claude_native_event'] = deepcopy(msg)
        return converted

    @staticmethod
    def _read_native_block(start, events):
        block = deepcopy(start['content_block'])
        fields = {'text_delta': ('text', 'text'), 'thinking_delta': ('thinking', 'thinking'),
                  'signature_delta': ('thinking', 'signature'), 'input_json_delta': ('tool_use', 'partial_json')}
        partial_json = []
        for event in events:
            if event.get('index') != start['index']:
                return None
            if event.get('type') == 'content_block_stop':
                if partial_json:
                    try:
                        block['input'] = json.loads(''.join(partial_json))
                    except ValueError:
                        return None
                return block
            if event.get('type') != 'content_block_delta':
                return None
            delta = event.get('delta', {})
            block_type, field = fields.get(delta.get('type'), (None, None))
            value = delta.get(field)
            if block_type is None or block.get('type') != block_type or not isinstance(value, str):
                return None
            if field == 'partial_json':
                partial_json.append(value)
            else:
                block[field] = block.get(field, '') + value
        return None

    @classmethod
    def _collect_native_content(cls, events):
        if len(events) == 1 and events[0].get('type') == 'message':
            event = events[0]
            return deepcopy(event.get('content', [])) if event.get('stop_reason') else None
        if not events or events[0].get('type') != 'message_start' or events[-1].get('type') != 'message_stop':
            return None
        body = iter(events[1:-1])
        blocks, finished = [], False
        for event in body:
            kind = event.get('type')
            if kind == 'message_delta':
                finished = finished or bool(event.get('delta', {}).get('stop_reason'))
            elif kind == 'content_block_start' and not finished and event.get('index') == len(blocks):
                block = cls._read_native_block(event, body)
                if block is None:
                    return None
                blocks.append(block)
            else:
                return None
        return blocks if finished else None

    def _merge_stream_result(self, src, force_join=False):
        events = [frame['_claude_native_event'] for frame in src
                  if isinstance(frame, dict) and '_claude_native_event' in frame]
        if not events:
            return super()._merge_stream_result(src, force_join)
        frames = [{key: deepcopy(value) for key, value in frame.items() if key != '_claude_native_event'}
                  for frame in src]
        merged = super()._merge_stream_result(frames, force_join)
        blocks = self._collect_native_content(events)
        if blocks is not None and any(block.get('type') in {'thinking', 'redacted_thinking'} for block in blocks):
            if any((block.get('type') == 'thinking' and not block.get('signature'))
                   or (block.get('type') == 'redacted_thinking' and not block.get('data')) for block in blocks):
                return merged
            # Reconstruct once, after complete blocks, rather than merging signature fragments
            # with the generic delta merger (which can collapse identical string fragments).
            native = self._convert_visible_message({'type': 'message', 'content': blocks})
            message = native['choices'][0]['message']
            message[_PROVIDER_ITEMS] = {'protocol': 'anthropic', 'content': blocks,
                                        'output_tokens': self._extract_usage(frames).get('completion_tokens', -1)}
            choice = merged['choices'][0]
            choice.pop('delta', None)
            choice['message'] = message
        return merged

    def _convert_visible_message(self, msg: Dict[str, Any]):
        msg_type = msg.get('type', '')
        if msg_type == 'message':  # non-stream response
            text = ''.join(b.get('text', '') for b in msg.get('content', []) if b.get('type') == 'text')
            tool_calls = [
                {'id': b['id'], 'type': 'function',
                 'function': {'name': b['name'], 'arguments': json.dumps(b.get('input', {}), ensure_ascii=False)}}
                for b in msg.get('content', []) if b.get('type') == 'tool_use'
            ]
            message: Dict[str, Any] = {'role': 'assistant', 'content': text}
            if tool_calls:
                message['tool_calls'] = tool_calls
            usage = msg.get('usage', {})
            return {'choices': [{'message': message,
                                 'finish_reason': ClaudeChat._FINISH_REASONS.get(msg.get('stop_reason'), 'unknown')}],
                    'usage': {'prompt_tokens': usage.get('input_tokens', -1),
                              'completion_tokens': usage.get('output_tokens', -1)}}
        if msg_type == 'content_block_delta':
            delta_obj = msg.get('delta', {})
            if delta_obj.get('type') == 'thinking_delta':
                return {'choices': [{'delta': {'reasoning_content': delta_obj.get('thinking', '')}}]}
            if delta_obj.get('type') == 'text_delta':
                return {'choices': [{'delta': {'role': 'assistant', 'content': delta_obj.get('text', '')}}]}
            if delta_obj.get('type') == 'input_json_delta':
                # Messages has one assistant choice. The stream index identifies a content block.
                call = {'index': msg.get('index', 0), 'function': {'arguments': delta_obj.get('partial_json', '')}}
                return {'choices': [{'delta': {'tool_calls': [call]}}]}
        if msg_type == 'content_block_start':
            block = msg.get('content_block', {})
            if block.get('type') == 'tool_use':
                # Emit the tool call header (id + name) as the first delta
                call = {'index': msg.get('index', 0), 'id': block['id'], 'type': 'function',
                        'function': {'name': block['name'], 'arguments': ''}}
                return {'choices': [{'delta': {'role': 'assistant', 'content': '', 'tool_calls': [call]}}]}
        if msg_type == 'message_start':
            usage = msg.get('message', {}).get('usage', {})
            return {'choices': [{'delta': {'role': 'assistant', 'content': ''}}],
                    'usage': {'prompt_tokens': usage.get('input_tokens', -1), 'completion_tokens': -1}}
        if msg_type == 'message_delta':
            usage = msg.get('usage', {})
            return {'choices': [{'delta': {'role': 'assistant', 'content': ''},
                                 'finish_reason': ClaudeChat._FINISH_REASONS.get(
                                     msg.get('delta', {}).get('stop_reason'), 'unknown')}],
                    'usage': {'prompt_tokens': -1, 'completion_tokens': usage.get('output_tokens', -1)}}
        return ''  # ping / content_block_stop / message_stop → filtered out

    @staticmethod
    def _merge_request_usage(existing, message):
        usage = dict(existing or {'prompt_tokens': -1, 'completion_tokens': -1})
        for key, value in (message.get('usage') or {}).items():
            if key in ('prompt_tokens', 'completion_tokens') and isinstance(value, (int, float)) and value >= 0:
                usage[key] = value
        usage['provider_usage'] = {key: usage[key] for key in ('prompt_tokens', 'completion_tokens')}
        return usage

    @classmethod
    def _extract_usage(cls, frames):
        usage = cls._merge_request_usage(None, {})
        for frame in frames:
            usage = cls._merge_request_usage(usage, frame)
        return usage

    def _update_usage(self, message, state):
        state.usage = self._merge_request_usage(state.usage, message)

    def _parse_response_frame(self, msg: Union[str, bytes], stream_output: bool):
        parser = self._response_parser(stream_output)
        return parser.parse_response_frame(msg) if stream_output else parser.parse_json_payload(msg)
