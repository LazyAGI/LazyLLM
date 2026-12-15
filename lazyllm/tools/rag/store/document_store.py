import hashlib
import os
import re
import time
import traceback
import lazyllm
from collections import defaultdict
from typing import Optional, List, Union, Set, Dict, Callable, Any, Tuple
from pathlib import Path
from lazyllm import LOG, once_wrapper

from .store_base import (LazyLLMStoreBase, StoreCapability, SegmentType, Segment, INSERT_BATCH_SIZE,
                         BUILDIN_GLOBAL_META_DESC, DEFAULT_KB_ID)
from .hybrid import HybridStore, MapStore
from ..default_index import DefaultIndex
from ..utils import parallel_do_embedding

from ..doc_node import DocNode, QADocNode, ImageDocNode, JsonDocNode, RichDocNode
from ..index_base import IndexBase
from ..data_type import DataType
from ..global_metadata import GlobalMetadataDesc, RAG_DOC_ID, RAG_KB_ID
from ..similarity import registered_similarities


class _DocumentStore(object):
    _SLICE_KEY = '_lazyllm_slice_v1'
    _COLLECTION_NAME_PATTERN = re.compile(r'[^a-z0-9_]+')
    _COLLECTION_NAME_MAX_LEN = 255

    def __init__(self, store: Union[Dict, LazyLLMStoreBase],
                 group_embed_keys: Optional[Dict[str, Set[str]]] = None, embed: Optional[Dict[str, Callable]] = None,
                 embed_dims: Optional[Dict[str, int]] = None, embed_datatypes: Optional[Dict[str, DataType]] = None,
                 global_metadata_desc: Optional[Dict[str, GlobalMetadataDesc]] = None):
        self._group_embed_keys = group_embed_keys
        self._embed = embed
        self._embed_dims = embed_dims
        self._embed_datatypes = embed_datatypes
        self._global_metadata_desc = (global_metadata_desc or {}) | BUILDIN_GLOBAL_META_DESC
        self._activated_groups = set()
        self._indices = {}
        self._impl = self._prepare_store(store)
        if self._impl.supports_index_registration:
            self._indices['default'] = DefaultIndex(self._embed, self)

    def _prepare_store(self, store: Union[Dict, LazyLLMStoreBase]) -> LazyLLMStoreBase:
        if isinstance(store, dict):
            # create store from store config
            if store.get('indices'): store = self._convert_legacy_to_config(store)
            store = self._create_store_from_config(store)
        if store.capability == StoreCapability.VECTOR:
            segment_store = MapStore(uri=os.path.join(store.dir, 'segments.db') if store.dir else None)
            return HybridStore(segment_store=segment_store, vector_store=store)
        return store

    def _make_store(self, cfg: Dict[str, Any]) -> LazyLLMStoreBase:
        if not cfg: return None
        stype = cfg.get('type')
        cls = getattr(lazyllm.store, stype, None)
        if not cls:
            raise NotImplementedError(f'Not implemented store type: {stype}')
        return cls(**cfg.get('kwargs', {}))

    def _convert_legacy_to_config(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        indices = cfg.pop('indices')
        if indices.get('smart_embedding_index'):
            LOG.warning('[_DocumentStore] `smart_embedding_index` is deprecated, converted to milvus type config')
        else:
            raise ValueError(f'[_DocumentStore] Unsupported index type: {indices.keys()}')
        index_config = indices.get('smart_embedding_index')
        backend = index_config.get('backend')
        if not backend:
            raise ValueError('backend is required in indices')
        cfg = {'type': backend, 'kwargs': index_config.get('kwargs', {})}
        return cfg

    def _normalize_store_config(self, cfg: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if 'type' in cfg:
            store_type = cfg['type']
            cls = getattr(lazyllm.store, store_type, None)
            if not cls:
                raise NotImplementedError(f'Not implemented store type: {store_type}')
            cap = getattr(cls, 'capability', None)
            if cap is None:
                raise AttributeError(f'{cls.__name__} must define class attribute "capability"')

            if cap in (StoreCapability.ALL, StoreCapability.SEGMENT):
                return cfg, {}
            elif cap == StoreCapability.VECTOR:
                return {}, cfg
            else:
                raise ValueError(f'Unsupported capability {cap} for {cls.__name__}')
        return cfg.get('segment_store', {}) or {}, cfg.get('vector_store', {}) or {}

    def _create_store_from_config(self, cfg: Optional[Dict[str, Any]] = None) -> LazyLLMStoreBase:
        seg_cfg, vec_cfg = self._normalize_store_config(cfg)

        seg_store = self._make_store(seg_cfg)
        vec_store = self._make_store(vec_cfg)

        if not seg_store and not vec_store:
            raise ValueError('Provide either "type" or "segment_store"/"vector_store" in config.')

        if seg_store:
            assert seg_store.capability in (StoreCapability.ALL, StoreCapability.SEGMENT), \
                'Segment store must be a segment store'
        if vec_store:
            assert vec_store.capability in (StoreCapability.ALL, StoreCapability.VECTOR), \
                'Vector store must be a vector store'

        if seg_store and vec_store:
            return HybridStore(segment_store=seg_store, vector_store=vec_store)

        if seg_store and not vec_store:
            return seg_store
        if vec_store and not seg_store:
            if vec_store.capability == StoreCapability.VECTOR:
                db_path = getattr(vec_store, 'dir', None)
                if db_path:
                    p = Path(db_path)
                    segment_uri = str(p.with_name(f'lazyllm_{p.stem}_segments.db'))
                else:
                    segment_uri = None
                segment_store = MapStore(uri=segment_uri)
                return HybridStore(segment_store=segment_store, vector_store=vec_store)
            return vec_store
        # should not reach here
        raise RuntimeError('Unexpected store creation state')

    @once_wrapper(reset_on_pickle=True)
    def _seg_init(self):
        self._impl.seg_connect(global_metadata_desc=self._global_metadata_desc)

    @once_wrapper(reset_on_pickle=True)
    def _vec_init(self):
        if not (self._impl.capability & StoreCapability.VECTOR):
            return
        schema_dims, schema_datatypes = self._impl.try_read_dims_from_schema(
            [self._gen_collection_name(group) for group in self.activated_groups()]
        )
        if schema_dims or schema_datatypes:
            LOG.info('[_DocumentStore] Inferred embed dims from existing store schema')
        self._embed_dims = dict(**(self._embed_dims or {}), **schema_dims)
        self._embed_datatypes = dict(**(self._embed_datatypes or {}), **schema_datatypes)
        self._impl.vec_connect(
            embed_dims=self._embed_dims, embed_datatypes=self._embed_datatypes,
            embed=self._embed,
            global_metadata_desc=self._global_metadata_desc,
            collections=[self._gen_collection_name(group) for group in self.activated_groups()]
        )

    @staticmethod
    def _normalize_collection_raw_name(raw_name: str) -> str:
        normalized = _DocumentStore._COLLECTION_NAME_PATTERN.sub('_', raw_name).strip('_')
        if not normalized:
            normalized = 'col'
        if normalized[0].isdigit():
            normalized = f'col_{normalized}'
        if normalized == raw_name and len(normalized) <= _DocumentStore._COLLECTION_NAME_MAX_LEN:
            return normalized
        digest = hashlib.sha1(raw_name.encode()).hexdigest()[:12]
        max_prefix_len = _DocumentStore._COLLECTION_NAME_MAX_LEN - len(digest) - 1
        prefix = normalized[:max_prefix_len].rstrip('_') or 'col'
        return f'{prefix}_{digest}'

    @property
    def seg_impl(self):
        self._seg_init()
        return self._impl

    @property
    def vector_initialized_impl(self):
        self._seg_init()
        self._vec_init()
        return self._impl

    def activate_group(self, groups: Union[str, List[str]]) -> bool:
        if isinstance(groups, str):
            groups = [groups]
        for group in groups:
            if group not in self._activated_groups:
                self._activated_groups.add(group)
        return True

    def activate_group_with_connect(self, group_name: str, embed_keys: Optional[List[str]] = None) -> bool:
        if group_name not in self._activated_groups:
            self._activated_groups.add(group_name)
        if embed_keys:
            self._group_embed_keys[group_name] = embed_keys
        collection_name = self._gen_collection_name(group_name)
        if hasattr(self.vector_initialized_impl, 'create_collection'):
            try:
                self.vector_initialized_impl.create_collection(collection_name)
            except Exception as e:
                LOG.warning(f'[_DocumentStore] create_collection({collection_name}) failed: {e}')
                return False
        return True

    def drop_collection(self, group_name: str) -> bool:
        collection_name = self._gen_collection_name(group_name)
        ok = True
        if hasattr(self.vector_initialized_impl, 'drop_collection'):
            try:
                self.vector_initialized_impl.drop_collection(collection_name)
                LOG.info(f'[_DocumentStore] Dropped collection {collection_name} for group {group_name}')
            except Exception as e:
                LOG.warning(f'[_DocumentStore] drop_collection({collection_name}) failed: {e}')
                ok = False
        self._activated_groups.discard(group_name)
        self._group_embed_keys.pop(group_name, None)
        return ok

    def activated_groups(self) -> List[str]:
        return list(self._activated_groups)

    def is_group_active(self, group: str) -> bool:
        return group in self._activated_groups

    def is_group_empty(self, group: str) -> bool:
        return not self.seg_impl.get(self._gen_collection_name(group), {}, limit=10)

    def _upsert_segments(self, group: str, segments: List[dict]) -> None:
        collection_name = self._gen_collection_name(group)
        if not self.vector_initialized_impl.upsert(collection_name, segments):
            raise RuntimeError(f'[_DocumentStore] Failed to upsert segments for group {group}')

    def _upsert_segment_data(self, group: str, segments: List[dict]) -> None:
        collection_name = self._gen_collection_name(group)
        store = self.vector_initialized_impl
        if isinstance(store, HybridStore):
            data = [{k: v for k, v in segment.items() if k != 'embedding'} for segment in segments]
            if not store.segment_store.upsert(collection_name=collection_name, data=data):
                raise RuntimeError(f'[_DocumentStore] Failed to upsert segment data for group {group}')
        elif not store.upsert(collection_name, segments):
            raise RuntimeError(f'[_DocumentStore] Failed to upsert segment data for group {group}')

    def update_nodes(self, nodes: List[DocNode], copy: bool = False,  # noqa: C901
                     skip_embed_groups: Optional[Set[str]] = None):
        if not nodes:
            return
        try:
            if self._embed and self.vector_initialized_impl.capability == StoreCapability.SEGMENT:
                LOG.warning(f'[_DocumentStore] Embed is provided'
                            f' but store {self.vector_initialized_impl} does not support embedding')
            nodes_to_embed = [n for n in nodes
                              if not n.is_null_node and n._group not in (skip_embed_groups or set())]
            group_segments = defaultdict(list)
            for node in nodes:
                group_segments[node._group].append(self._serialize_node(node))
            # upsert batch segments
            _t_store = time.time()
            for group, segments in group_segments.items():
                if not self.is_group_active(group):
                    LOG.warning(f'[_DocumentStore] Group {group} is not active, skip')
                    continue
                for i in range(0, len(segments), INSERT_BATCH_SIZE):
                    upsert = self._upsert_segments if copy else self._upsert_segment_data
                    upsert(group, segments[i:i + INSERT_BATCH_SIZE])
            embedding_error = None
            if self._embed and self.vector_initialized_impl.need_embedding and not copy and nodes_to_embed:
                _t_emb = time.time()
                try:
                    parallel_do_embedding(self._embed, [], nodes_to_embed, self._group_embed_keys)
                except Exception as exc:
                    embedding_error = exc
                embedded_segments = defaultdict(list)
                for node in nodes_to_embed:
                    keys = self._group_embed_keys.get(node._group) if self._group_embed_keys else self._embed.keys()
                    if not keys:
                        continue
                    if not node.has_missing_embedding(keys):
                        embedded_segments[node._group].append(self._serialize_node(node))
                for group, segments in embedded_segments.items():
                    for i in range(0, len(segments), INSERT_BATCH_SIZE):
                        self._upsert_segments(group, segments[i:i + INSERT_BATCH_SIZE])
                LOG.info(f'[BENCHMARK] phase=embed elapsed={time.time() - _t_emb:.3f}s '
                         f'nodes={len(nodes_to_embed)}')
            # update indices
            for index in self._indices.values():
                index.update([node for node in nodes if not node.is_null_node])
            LOG.info(f'[BENCHMARK] phase=store elapsed={time.time() - _t_store:.3f}s nodes={len(nodes)}')
            if embedding_error:
                embedding_error._lazyllm_segments_persisted = True
                raise embedding_error
        except Exception as e:
            LOG.error(f'[_DocumentStore] Failed to update nodes: {e}')
            LOG.error(traceback.format_exc())
            raise

    def remove_nodes(self, uids: Optional[List[str]] = None, doc_ids: Optional[Set] = None,
                     group: Optional[str] = None, kb_id: Optional[str] = None,
                     node_group_ids_to_delete: Optional[List[str]] = None, **kwargs) -> None:
        # remove a set of nodes by uids
        # remove the nodes of the whole file -- doc ids only
        # remove the nodes of a certain group for one file -- doc ids and group (kb_id is optional)
        # forbid to remove the nodes from multiple kb
        # If the store has never been successfully initialized (e.g. the document was never
        # parsed), there is nothing to delete in the vector DB.  Skip gracefully.
        if not self._seg_init.flag:
            LOG.info('[_DocumentStore] remove_nodes: store not yet initialized, nothing to delete')
            return
        try:
            criteria = {}
            if uids:
                criteria = {'uid': uids}
            if doc_ids:
                criteria[RAG_DOC_ID] = doc_ids
            if kb_id:
                criteria[RAG_KB_ID] = kb_id
            if not group:
                if node_group_ids_to_delete is not None:
                    # Only delete data for the specified node groups (used for unbind_algo).
                    groups = [g for g in self._activated_groups if g in node_group_ids_to_delete]
                else:
                    groups = self._activated_groups
            else:
                groups = [group]
            for group in groups:
                if not self.is_group_active(group):
                    LOG.warning(f'[_DocumentStore] Group {group} is not active, skip')
                    continue
                self.seg_impl.delete(self._gen_collection_name(group), criteria)
            # update indices
            for index in self._indices.values():
                index.remove(uids, group)
        except Exception as e:
            LOG.error(f'[_DocumentStore] Failed to remove nodes: {e}')
            raise

    def get_nodes(self, uids: Optional[List[str]] = None, doc_ids: Optional[Set] = None,
                  group: Optional[str] = None, kb_id: Optional[str] = None,
                  limit: Optional[int] = None, offset: int = 0, return_total: bool = False,
                  numbers: Optional[Set] = None, sort_by_number: bool = False,
                  include_null: bool = False, **kwargs) -> Union[List[DocNode], Tuple[List[DocNode], int]]:
        try:
            result = self._get_segments(uids=uids, doc_ids=doc_ids, group=group,
                                        kb_id=kb_id, numbers=numbers, limit=limit,
                                        offset=offset, return_total=return_total,
                                        sort_by_number=sort_by_number, include_null=include_null, **kwargs)
            if return_total:
                segments, total = result
                nodes = [self._deserialize_node(segment) for segment in segments]
                nodes = nodes if include_null else [node for node in nodes if not node.is_null_node]
                return nodes, total
            nodes = [self._deserialize_node(segment) for segment in result]
            return nodes if include_null else [node for node in nodes if not node.is_null_node]
        except Exception as e:
            LOG.error(f'[_DocumentStore] Failed to get nodes: {e}')
            raise

    def get_segments(self, uids: Optional[List[str]] = None, doc_ids: Optional[Set] = None,
                     group: Optional[str] = None, kb_id: Optional[str] = None,
                     limit: Optional[int] = None, offset: int = 0, return_total: bool = False,
                     numbers: Optional[Set] = None, sort_by_number: bool = False,
                     include_null: bool = False, **kwargs) -> Union[List[dict], Tuple[List[dict], int]]:
        result = self._get_segments(uids, doc_ids, group, kb_id, limit, offset, return_total, numbers,
                                    sort_by_number, include_null, **kwargs)
        rows = result[0] if return_total else result
        visible = [self._unpack_slice(row)[0] for row in rows]
        return (visible, result[1]) if return_total else visible

    def _get_segments(self, uids: Optional[List[str]] = None, doc_ids: Optional[Set] = None,
                      group: Optional[str] = None, kb_id: Optional[str] = None,
                      limit: Optional[int] = None, offset: int = 0, return_total: bool = False,
                      numbers: Optional[Set] = None, sort_by_number: bool = False,
                      include_null: bool = False, **kwargs) -> Union[List[dict], Tuple[List[dict], int]]:
        # get a set of segments by uids
        # get the segments of the whole file -- doc ids only
        # get the segments of a certain group for one file -- doc ids and group (kb_id is optional)
        # forbid to get the segments from multiple kb (only one kb_id is allowed)
        # pagination is applied after merging groups; group=None uses sorted activation order for stability
        # return_total triggers a full scan to count all matching segments
        try:
            limit, offset = self._normalize_pagination(limit, offset)
            criteria = self._build_get_criteria(uids, doc_ids, kb_id, numbers, kwargs.get('parent'))
            groups = self._resolve_groups(group)
            if self._can_use_native_segment_pagination(groups, sort_by_number):
                result = self.seg_impl.get(
                    self._gen_collection_name(groups[0]),
                    criteria,
                    limit=limit,
                    offset=offset,
                    return_total=return_total,
                    sort_by_number=sort_by_number,
                    **kwargs,
                )
                if return_total:
                    segments, total = result if isinstance(result, tuple) else (result, len(result))
                    if not include_null:
                        original_len = len(segments)
                        segments = [segment for segment in segments
                                    if not segment.get('meta', {}).get('_lazyllm_null_node')]
                        total -= original_len - len(segments)
                    return segments, total
                segments = result[0] if isinstance(result, tuple) else result
                return segments if include_null else [
                    segment for segment in segments if not segment.get('meta', {}).get('_lazyllm_null_node')]
            segments = []
            for group in groups:
                if not self.is_group_active(group):
                    LOG.warning(f'[_DocumentStore] Group {group} is not active, skip')
                    continue
                segments.extend(self.seg_impl.get(self._gen_collection_name(group), criteria, **kwargs))
            if not include_null:
                segments = [segment for segment in segments
                            if not segment.get('meta', {}).get('_lazyllm_null_node')]
            if sort_by_number:
                segments = self._sort_segments_by_number(segments)
            total = len(segments)
            segments = self._slice_segments(segments, limit, offset)
            return (segments, total) if return_total else segments
        except Exception as e:
            LOG.error(f'[_DocumentStore] Failed to get segments: {e}')
            raise

    def update_doc_meta(self, doc_id: str, metadata: dict, kb_id: str = None) -> None:
        kb_id = metadata.get(RAG_KB_ID, None) if kb_id is None else kb_id
        segments = self._get_segments(doc_ids=[doc_id], kb_id=kb_id, return_total=False)
        if not segments:
            LOG.warning(f'[_DocumentStore] No segments found for doc_id: {doc_id} in dataset: {kb_id}')
            return
        group_segments = defaultdict(list)
        for segment in segments:
            segment['global_meta'].update(metadata)
            group_segments[segment.get('group')].append(segment)
        for group, segments in group_segments.items():
            self._upsert_segments(group, segments)
        LOG.info(f'[_DocumentStore] Updated metadata for doc_id: {doc_id} in dataset: {kb_id}')
        return

    @staticmethod
    def _normalize_pagination(limit: Optional[int], offset: Optional[int]) -> Tuple[Optional[int], int]:
        if offset is None or offset < 0:
            offset = 0
        if limit is not None and limit < 0:
            limit = None
        return limit, offset

    @staticmethod
    def _slice_segments(segments: List[dict], limit: Optional[int], offset: int) -> List[dict]:
        if offset > 0 or limit is not None:
            end = None if limit is None else offset + limit
            return segments[offset:end]
        return segments

    @staticmethod
    def _sort_segments_by_number(segments: List[dict]) -> List[dict]:
        return sorted(segments, key=lambda segment: (segment.get('number', 0), segment.get('uid', '')))

    def _resolve_groups(self, group: Optional[str]) -> List[str]:
        if not group:
            return sorted(self._activated_groups)
        return [group]

    def _can_use_native_segment_pagination(self, groups: List[str], sort_by_number: bool) -> bool:
        if len(groups) != 1 or not sort_by_number:
            return False
        store = getattr(self._impl, 'segment_store', self._impl)
        return store.__class__.__name__ in {'MapStore', 'OpenSearchStore', 'ElasticSearchStore', 'SQLiteStore'}

    def _build_get_criteria(self, uids: Optional[List[str]], doc_ids: Optional[Set],
                            kb_id: Optional[str], numbers: Optional[Set] = None,
                            parent: Optional[Union[str, List[str]]] = None) -> Dict[str, Any]:
        criteria: Dict[str, Any] = {}
        if uids:
            criteria = {'uid': uids}
        if doc_ids:
            criteria[RAG_DOC_ID] = list(set(doc_ids))
        if kb_id:
            criteria[RAG_KB_ID] = kb_id
        if numbers:
            criteria['number'] = list(set(numbers))
        if parent:
            criteria['parent'] = parent
        return criteria

    def query(self, query: str, group_name: str, similarity_name: Optional[str] = None,
              similarity_cut_off: Union[float, Dict[str, float]] = float('-inf'),
              topk: Optional[int] = 10, embed_keys: Optional[List[str]] = None,
              filters: Optional[Dict[str, Union[str, int, List, Set]]] = None, **kwargs) -> List[DocNode]:
        embed_keys = self._validate_query_params(group_name, similarity_name, embed_keys)
        segments = []
        if embed_keys:
            if self.vector_initialized_impl.capability == StoreCapability.SEGMENT:
                raise ValueError(f'[_DocumentStore] Embed keys {embed_keys}'
                                 ' are not supported when no vector store is provided')
            # vector search
            collection_name = self._gen_collection_name(group_name)
            if not self.vector_initialized_impl.collection_exists(collection_name):
                LOG.warning(f'[_DocumentStore] collection {collection_name!r} does not exist, '
                            f'skipping vector search for group {group_name!r}')
                return []
            for embed_key in embed_keys:
                query_embedding = self._embed.get(embed_key)(query)
                search_res = self.vector_initialized_impl.search(
                    collection_name=collection_name, query=query, query_embedding=query_embedding,
                    topk=topk, filters=filters, embed_key=embed_key, **kwargs)
                if search_res:
                    sim_cut_off = similarity_cut_off if isinstance(similarity_cut_off, float)\
                        else similarity_cut_off[embed_key]
                    segments.extend([res for res in search_res if res.get('score', 0) >= sim_cut_off])
        else:
            # text search
            if self.vector_initialized_impl.capability == StoreCapability.VECTOR:
                raise ValueError('[_DocumentStore] Text search is not supported when no segment store is provided')
            segments.extend(self.vector_initialized_impl.search(
                collection_name=self._gen_collection_name(group_name), query=query,
                topk=topk, filters=filters, **kwargs))
        nodes = [self._deserialize_node(segment, segment.get('score', 0)) for segment in segments]
        return [node for node in nodes if not node.is_null_node]

    def keyword_search(self, group, keyword, doc_id='', kb_id=None,
                       phrase=True, sort_by='score', size=10, file_name=None):
        self._seg_init()
        store = getattr(self._impl, 'segment_store', self._impl)
        rows = store.keyword_search(
            collection_name=self._gen_collection_name(group),
            keyword=keyword, doc_id=doc_id, kb_id=kb_id,
            phrase=phrase, sort_by=sort_by, size=size,
            file_name=file_name,
        )
        return [self._unpack_slice(row)[0] for row in rows]

    def _validate_query_params(self, group_name: str, similarity: str,
                               embed_keys: Optional[List[str]] = None, **kwargs):
        assert self.is_group_active(group_name), f'[_DocumentStore] Group {group_name} is not active'
        if similarity:
            if similarity in registered_similarities:
                _, mode, _ = registered_similarities[similarity]
                if mode == 'embedding' and self._impl.capability == StoreCapability.SEGMENT:
                    raise ValueError(f'[_DocumentStore] Similarity {similarity} is not supported, '
                                     f'embedding similarity is supported for vector or hybrid store')
                elif mode == 'text' and self._impl.capability == StoreCapability.VECTOR:
                    raise ValueError(f'[_DocumentStore] Similarity {similarity} is not supported, '
                                     'text similarity is supported for segment or hybrid store')
                if mode == 'embedding' and embed_keys is None:
                    group_keys = self._group_embed_keys.get(group_name) if self._group_embed_keys else None
                    embed_keys = list(group_keys) if group_keys else list(self._embed.keys())
            else:
                raise ValueError(f'[_DocumentStore] Similarity {similarity} is not supported')

        if embed_keys:
            assert self._impl.capability != StoreCapability.SEGMENT, \
                f'[_DocumentStore] Embed {embed_keys} not supported when no vector store provided'
            assert all(key in self._embed for key in embed_keys), \
                f'[_DocumentStore] Embed {embed_keys} not supported'
        return embed_keys

    def clear_cache(self, groups: Optional[List[str]] = None) -> None:
        if not groups:
            groups = self._activated_groups
        elif isinstance(groups, str):
            groups = [groups]
        elif isinstance(groups, (tuple, list, set)):
            groups = list(groups)
        else:
            raise TypeError(f'Invalid type {type(groups)} for groups, expected list of str')
        for group in groups:
            self.seg_impl.delete(self._gen_collection_name(group))

    def register_index(self, type: str, index: IndexBase) -> None:
        assert self._impl.supports_index_registration, \
            f'[_DocumentStore] Store {type(self._impl)} does not support index registration'
        self._indices[type] = index

    def get_index(self, type: Optional[str] = None) -> Optional[IndexBase]:
        return self._indices.get(type)

    def _serialize_node(self, node: DocNode) -> dict:
        segment = Segment(
            uid=node._uid,
            doc_id=node.global_metadata.get(RAG_DOC_ID),
            group=node._group,
            content=node.text,
            meta=dict(node.metadata),
            global_meta=dict(node.global_metadata),
            number=node.metadata.get('lazyllm_store_num', 0),
            kb_id=node.global_metadata.get(RAG_KB_ID, DEFAULT_KB_ID),
            excluded_embed_metadata_keys=node.excluded_embed_metadata_keys,
            excluded_llm_metadata_keys=node.excluded_llm_metadata_keys,
            copy_source=node._copy_source or {},
        )
        if node.parent:
            segment.parent = node.parent._uid if isinstance(node.parent, DocNode) else node.parent
        if isinstance(node, QADocNode):
            segment.type = SegmentType.QA.value
            segment.answer = node.answer
        elif isinstance(node, ImageDocNode):
            segment.type = SegmentType.IMAGE.value
            segment.image_keys = [node.image_path] if node.image_path else []
        elif isinstance(node, JsonDocNode):
            segment.type = SegmentType.JSON.value
            segment.content = node._serialize_content()
        elif isinstance(node, RichDocNode):
            segment.type = SegmentType.RICH.value
            segment.content = node._serialize_nodes()
        res = segment.model_dump()
        # Keep recovery state separate from text, transform metadata and
        # model input. Older readers already understand the exclusion lists.
        marker = getattr(node, '_slice_marker', None)
        if marker is not None:
            res['meta'][self._SLICE_KEY] = marker
            for field in ('excluded_embed_metadata_keys', 'excluded_llm_metadata_keys'):
                if self._SLICE_KEY not in res[field]:
                    res[field].append(self._SLICE_KEY)
        # For speed up, add embedding after serialization
        if node.embedding:
            res['embedding'] = {k: v for k, v in node.embedding.items()}
        return res

    def _unpack_slice(self, data):
        metadata = data.get('meta') or {}
        if self._SLICE_KEY not in metadata:
            return data, None
        embed = data.get('excluded_embed_metadata_keys') or []
        llm = data.get('excluded_llm_metadata_keys') or []
        if self._SLICE_KEY not in embed or self._SLICE_KEY not in llm:
            # Keyword search can project only the metadata, without exclusions.
            value = metadata[self._SLICE_KEY]
            if not (isinstance(value, list) and len(value) == 3 and isinstance(value[2], str)
                    and re.fullmatch('[0-9a-f]{64}', value[2])):
                return data, None
        clean = dict(data, meta=dict(metadata))
        marker = clean['meta'].pop(self._SLICE_KEY)
        if self._SLICE_KEY in embed:
            clean['excluded_embed_metadata_keys'] = [k for k in embed if k != self._SLICE_KEY]
        if self._SLICE_KEY in llm:
            clean['excluded_llm_metadata_keys'] = [k for k in llm if k != self._SLICE_KEY]
        return clean, marker

    def _deserialize_node(self, data: dict, score: Optional[float] = None) -> DocNode:
        segment_type = data.get('type', SegmentType.TEXT.value)
        data, marker = self._unpack_slice(data)
        common_parm = {
            'uid': data['uid'],
            'group': data['group'],
            'parent': data.get('parent', ''),
            'metadata': data.get('meta', {}),
            'global_metadata': data.get('global_meta', {}),
        }
        if segment_type == SegmentType.QA.value:
            node = QADocNode(**common_parm, query=data.get('content', ''), answer=data.get('answer', ''))
        elif segment_type == SegmentType.IMAGE.value:
            if not data.get('image_keys', []):
                raise ValueError('ImageDocNode does have any image_keys')
            node = ImageDocNode(**common_parm, image_path=data.get('image_keys')[0])
        elif segment_type == SegmentType.JSON.value:
            json_content = JsonDocNode._deserialize_content(data.get('content', ''))
            node = JsonDocNode(**common_parm, content=json_content)
        elif segment_type == SegmentType.RICH.value:
            node = RichDocNode(**common_parm, nodes=RichDocNode._deserialize_nodes(data.get('content', '')))
        else:
            node = DocNode(**common_parm, content=data.get('content', ''))
        node._slice_marker = marker
        node.excluded_embed_metadata_keys = data.get('excluded_embed_metadata_keys', [])
        node.excluded_llm_metadata_keys = data.get('excluded_llm_metadata_keys', [])
        node._copy_source = data.get('copy_source', None)
        if 'embedding' in data:
            node.embedding = {k: v for k, v in data.get('embedding', {}).items()}
        return node.with_sim_score(score) if score else node

    def _gen_collection_name(self, group: str) -> str:
        return self._normalize_collection_raw_name(f'col_{group}'.lower())
