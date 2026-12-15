from unittest.mock import MagicMock, patch

import pytest

from lazyllm.tools.rag.doc_node import DocNode
from lazyllm.tools.rag.doc_service.base import ReparseRequest, UploadRequest, AddFileItem
from lazyllm.tools.rag.parsing_service.base import AddDocRequest, FileInfo
from lazyllm.tools.rag.global_metadata import RAG_DOC_ID, RAG_DOC_PATH, RAG_KB_ID
from lazyllm.tools.rag.parsing_service.impl import _Processor
from lazyllm.tools.rag.store import LAZY_ROOT_NAME, MapStore
from lazyllm.tools.rag.store.document_store import _DocumentStore


class _Reader:
    def load_data(self, input_files, metadatas, split_nodes_by_type=True):
        metadata = metadatas[0]
        return {
            LAZY_ROOT_NAME: [
                DocNode(
                    uid='root-doc-1',
                    text='parsed text',
                    group=LAZY_ROOT_NAME,
                    global_metadata={
                        RAG_DOC_ID: metadata[RAG_DOC_ID],
                        RAG_DOC_PATH: input_files[0],
                        RAG_KB_ID: metadata[RAG_KB_ID],
                    },
                )
            ]
        }


def _processor():
    store = _DocumentStore(store=MapStore())
    store.activate_group(LAZY_ROOT_NAME)
    return _Processor(store)


def test_reparse_rejects_vector_rebuild_below_indexed():
    with pytest.raises(ValueError, match='reembed requires indexed'):
        ReparseRequest(doc_ids=['doc-1'], processing_level='chunked', strategy='reembed')


def test_processing_level_defaults_keep_legacy_indexed_behavior():
    request = UploadRequest(items=[AddFileItem(file_path='/tmp/doc.pdf')])
    assert request.processing_level == 'indexed'


@pytest.mark.parametrize('request_factory', [
    lambda: UploadRequest(items=[AddFileItem(file_path='/tmp/doc.pdf')], processing_level='stored'),
    lambda: ReparseRequest(doc_ids=['doc-1'], processing_level='stored'),
    lambda: AddDocRequest(file_infos=[FileInfo(file_path='/tmp/doc.pdf')], processing_level='stored'),
])
def test_stored_level_is_owned_by_caller_and_rejected_by_lazyllm(request_factory):
    with pytest.raises(ValueError, match='processing_level must be parsed, chunked, or indexed'):
        request_factory()


def test_parsed_level_stores_root_without_creating_chunks():
    processor = _processor()
    processor._create_nodes_recursive = lambda *args, **kwargs: pytest.fail('must not create chunks')

    processor.add_doc(
        input_files=['/tmp/doc.pdf'], ids=['doc-1'], metadatas=[{}], kb_id='kb-1',
        node_groups={}, reader=_Reader(), processing_level='parsed',
    )

    roots = processor.store.get_nodes(group=LAZY_ROOT_NAME, doc_ids=['doc-1'], kb_id='kb-1')
    assert len(roots) == 1


def test_per_parent_transform_assigns_document_wide_node_numbers():
    processor = _chunk_processor()
    parents = [_root('root-1'), _root('root-2')]
    processor.store.update_nodes(parents, copy=True)

    def split(parent_nodes, group_name, ref_path=None):
        parent = parent_nodes[0]
        return [
            DocNode(uid=f'{parent.uid}-a', text='a', group=group_name, parent=parent,
                    global_metadata=dict(parent.global_metadata)),
            DocNode(uid=f'{parent.uid}-b', text='b', group=group_name, parent=parent,
                    global_metadata=dict(parent.global_metadata)),
        ]

    transform = MagicMock()
    transform.pattern = False
    transform.batch_forward.side_effect = split
    with patch('lazyllm.tools.rag.parsing_service.impl.make_transform', return_value=transform):
        processor._create_nodes_impl(
            parents,
            'chunks',
            {'chunks': {'parent': LAZY_ROOT_NAME, 'transform': transform, 'signature': 'sig-v1'}},
        )

    chunks = processor.store.get_nodes(group='chunks', doc_ids=['doc-1'], kb_id='kb-1')
    assert sorted(node.number for node in chunks) == [1, 2, 3, 4]


def test_chunk_failure_keeps_successful_parse_root_for_retry():
    processor = _processor()

    def fail_chunks(*args, **kwargs):
        assert kwargs['skip_embedding'] is True
        raise RuntimeError('chunk failed')

    processor._create_nodes_recursive = fail_chunks

    with pytest.raises(RuntimeError, match='chunk failed'):
        processor.add_doc(
            input_files=['/tmp/doc.pdf'], ids=['doc-1'], metadatas=[{}], kb_id='kb-1',
            node_groups={}, reader=_Reader(), processing_level='chunked',
        )

    roots = processor.store.get_nodes(group=LAZY_ROOT_NAME, doc_ids=['doc-1'], kb_id='kb-1')
    assert len(roots) == 1


def _root(uid='root-1'):
    return DocNode(
        uid=uid, text='root', group=LAZY_ROOT_NAME,
        global_metadata={RAG_DOC_ID: 'doc-1', RAG_KB_ID: 'kb-1', RAG_DOC_PATH: '/tmp/doc.pdf'},
    )


def _chunk_processor(*, embed=None, group_embed_keys=None):
    store = _DocumentStore(store=MapStore(), embed=embed, group_embed_keys=group_embed_keys)
    store.activate_group([LAZY_ROOT_NAME, 'chunks', 'refs'])
    return _Processor(store)


def test_empty_transform_writes_hidden_null_node():
    processor = _chunk_processor()
    root = _root()
    processor.store.update_nodes([root], copy=True)
    transform = MagicMock()
    transform.batch_forward.return_value = []
    config = {'parent': LAZY_ROOT_NAME, 'transform': MagicMock(pattern=False), 'signature': 'sig-v1'}

    with patch('lazyllm.tools.rag.parsing_service.impl.make_transform', return_value=transform):
        result = processor._create_nodes_impl([root], 'chunks', {'chunks': config}, skip_embedding=True)

    assert result == []
    assert processor.store.get_nodes(group='chunks', doc_ids=['doc-1'], kb_id='kb-1') == []
    assert processor.store.get_segments(group='chunks', doc_ids=['doc-1'], kb_id='kb-1') == []
    markers = processor.store.get_nodes(
        group='chunks', doc_ids=['doc-1'], kb_id='kb-1', include_null=True)
    assert len(markers) == 1
    assert markers[0].is_null_node
    assert markers[0]._parent == root.uid


def test_missing_ref_skips_transform_without_null_node():
    processor = _chunk_processor()
    root = _root()
    processor.store.update_nodes([root], copy=True)
    transform = MagicMock()
    transform._get_ref_nodes.return_value = []
    config = {'parent': LAZY_ROOT_NAME, 'ref': 'refs', 'transform': MagicMock(pattern=False), 'signature': 'sig-v1'}

    with patch('lazyllm.tools.rag.parsing_service.impl.make_transform', return_value=transform):
        result = processor._create_nodes_impl(
            [root], 'chunks', {'chunks': config}, ref_path=['refs'], skip_embedding=True)

    assert result == []
    transform.batch_forward.assert_not_called()
    assert processor.store.get_nodes(group='chunks', include_null=True) == []


def test_fill_missing_accepts_null_node_as_completed():
    processor = _chunk_processor()
    root = _root()
    processor.store.update_nodes([root], copy=True)
    transform = MagicMock()
    transform.batch_forward.return_value = []
    config = {'parent': LAZY_ROOT_NAME, 'transform': MagicMock(pattern=False), 'signature': 'sig-v1'}

    with patch('lazyllm.tools.rag.parsing_service.impl.make_transform', return_value=transform):
        processor._create_nodes_impl([root], 'chunks', {'chunks': config}, skip_embedding=True)
        processor._create_nodes_impl(
            [root], 'chunks', {'chunks': config}, skip_embedding=True, only_missing=True)

    transform.batch_forward.assert_called_once()


def test_embedding_failure_keeps_segments_and_successful_vectors():
    failed = {'bad'}
    calls = []

    def embed(text):
        calls.append(text)
        if text in failed:
            raise ValueError('cannot embed')
        return [1.0, 2.0]

    processor = _chunk_processor(embed={'dense': embed}, group_embed_keys={'chunks': {'dense'}})
    nodes = [
        DocNode(uid='good', text='good', group='chunks', global_metadata={RAG_DOC_ID: 'doc-1', RAG_KB_ID: 'kb-1'}),
        DocNode(uid='bad', text='bad', group='chunks', global_metadata={RAG_DOC_ID: 'doc-1', RAG_KB_ID: 'kb-1'}),
    ]

    with pytest.raises(ValueError, match='cannot embed'):
        processor.store.update_nodes(nodes)

    stored = {node.uid: node for node in processor.store.get_nodes(group='chunks', doc_ids=['doc-1'], kb_id='kb-1')}
    assert set(stored) == {'good', 'bad'}
    assert stored['good'].embedding['dense'] == [1.0, 2.0]
    assert 'dense' not in stored['bad'].embedding
    failed.clear()
    processor.store.update_nodes(list(stored.values()))
    assert calls.count('good') == 1
    assert calls.count('bad') == 2
    completed = {node.uid: node for node in processor.store.get_nodes(group='chunks')}
    assert completed['bad'].embedding['dense'] == [1.0, 2.0]


def test_failed_parent_branch_is_skipped_but_successful_branch_reaches_children():
    store = _DocumentStore(store=MapStore())
    store.activate_group([LAZY_ROOT_NAME, 'parent', 'child'])
    processor = _Processor(store)
    roots = [_root('good-root'), _root('bad-root')]
    store.update_nodes(processor._set_nodes_number(roots), copy=True)

    parent_transform = MagicMock()

    failed = {'bad-root'}

    def create_parent(nodes, group_name, ref_path=None):
        root = nodes[0]
        if root.uid in failed:
            raise RuntimeError('parent chunk failed')
        node = DocNode(
            uid=f'parent-{root.uid}', text='parent', group=group_name, parent=root,
            global_metadata=dict(root.global_metadata),
        )
        root.children[group_name] = [node]
        return [node]

    parent_transform.batch_forward.side_effect = create_parent
    child_transform = MagicMock()

    def create_child(nodes, group_name, ref_path=None):
        parent = nodes[0]
        node = DocNode(
            uid=f'child-{parent.uid}', text='child', group=group_name, parent=parent,
            global_metadata=dict(parent.global_metadata),
        )
        parent.children[group_name] = [node]
        return [node]

    child_transform.batch_forward.side_effect = create_child
    transforms = {'parent-transform': parent_transform, 'child-transform': child_transform}
    node_groups = {
        LAZY_ROOT_NAME: {'parent': None, 'transform': None},
        'parent': {'parent': LAZY_ROOT_NAME, 'transform': MagicMock(pattern=False, name='parent-transform')},
        'child': {'parent': 'parent', 'transform': MagicMock(pattern=False, name='child-transform')},
    }

    def make(transform, group_name):
        return transforms[f'{group_name}-transform']

    with patch('lazyllm.tools.rag.parsing_service.impl.make_transform', side_effect=make):
        with pytest.raises(RuntimeError, match='parent chunk failed'):
            processor._create_nodes_recursive(
                roots, LAZY_ROOT_NAME, node_groups=node_groups, skip_embedding=True)

    assert {node.uid for node in store.get_nodes(group='parent')} == {'parent-good-root'}
    assert {node.uid for node in store.get_nodes(group='child')} == {'child-parent-good-root'}
    child_transform.batch_forward.assert_called_once()

    failed.clear()
    with patch('lazyllm.tools.rag.parsing_service.impl.make_transform', side_effect=make):
        processor._fill_missing_docs('parent', node_groups, ['doc-1'], 'kb-1', 'chunked')

    assert {node.uid for node in store.get_nodes(group='parent')} == {
        'parent-good-root', 'parent-bad-root'}
    assert {node.uid for node in store.get_nodes(group='child')} == {
        'child-parent-good-root', 'child-parent-bad-root'}
    assert parent_transform.batch_forward.call_count == 3
    assert child_transform.batch_forward.call_count == 2
    parents = store.get_nodes(group='parent', doc_ids=['doc-1'], kb_id='kb-1')
    children = store.get_nodes(group='child', doc_ids=['doc-1'], kb_id='kb-1')
    assert {node.uid: node.number for node in parents} == {
        'parent-good-root': 1,
        'parent-bad-root': 2,
    }
    assert {node.uid: node.number for node in children} == {
        'child-parent-good-root': 1,
        'child-parent-bad-root': 2,
    }


def _split_parents(processor, roots, sizes, **kwargs):
    counts = iter(sizes)

    def split(nodes, group_name, ref_path=None):
        parent, = nodes
        return [
            DocNode(uid=f'{parent.uid}-{i}', text=parent.uid, group=group_name, parent=parent,
                    global_metadata=dict(parent.global_metadata))
            for i in range(next(counts))
        ]

    transform = MagicMock(pattern=False)
    transform.batch_forward.side_effect = split
    with patch('lazyllm.tools.rag.parsing_service.impl.make_transform', return_value=transform):
        return processor._create_nodes_impl(roots, 'chunks', {'chunks': {'transform': transform}}, **kwargs)


def test_adjacent_parents_share_bounded_writes_within_document_only():
    processor = _chunk_processor()
    sizes = [1] * 30 + [3, 2, 1, 1, 0, 1, 36, 1]
    roots = [_root(f'r{i}') for i in range(len(sizes))]
    roots[32].global_metadata[RAG_DOC_ID] = 'doc-2'
    processor.store.update_nodes(roots, copy=True)
    with patch.object(processor.store, 'update_nodes', wraps=processor.store.update_nodes) as write:
        nodes = _split_parents(processor, roots, sizes, skip_embedding=True)
    assert [len(call.args[0]) for call in write.call_args_list] == [30, 5, 1, 1, 1, 1, 36, 1]
    assert all(call.kwargs['skip_embed_groups'] == {'chunks'} for call in write.call_args_list)
    assert [node.uid for node in nodes] == [f'r{i}-{j}' for i, size in enumerate(sizes) for j in range(size)]
    stored = processor.store.get_nodes(group='chunks', doc_ids=['doc-1'], kb_id='kb-1', include_null=True)
    assert sorted(node.number for node in stored) == list(range(sum(sizes)))
    assert nodes[35].number == 1


def test_failed_batch_retries_original_siblings_without_retransform_or_renumber():
    processor = _chunk_processor()
    roots = [_root(uid) for uid in ('first', 'bad', 'last')]
    processor.store.update_nodes(roots, copy=True)
    update = processor.store.update_nodes
    writes = []

    def write(nodes, **kwargs):
        writes.append([node.uid for node in nodes])
        if 'bad-0' in writes[-1]:
            raise RuntimeError('bad row')
        update(nodes, **kwargs)

    with patch.object(processor.store, 'update_nodes', side_effect=write), pytest.raises(RuntimeError) as exc:
        _split_parents(processor, roots, [2, 1, 1])
    assert writes == [['first-0', 'first-1', 'bad-0', 'last-0'], ['first-0', 'first-1'], ['bad-0'], ['last-0']]
    assert [node.number for node in exc.value._lazyllm_successful_nodes] == [1, 2, 4]
    assert sorted(node.number for node in processor.store.get_nodes(group='chunks')) == [1, 2, 4]


def test_failed_batch_embedding_keeps_text_and_recovers_other_parents():
    calls = []

    def embed(texts):
        calls.append([text.splitlines()[-1] for text in texts])
        if 'bad' in calls[-1]:
            raise ValueError('cannot embed')
        return [[1.0, 2.0] for _ in texts]

    embed.batch_size = 32
    processor = _chunk_processor(embed={'dense': embed}, group_embed_keys={'chunks': {'dense'}})
    roots = [_root(uid) for uid in ('first', 'bad', 'last')]
    processor.store.update_nodes(roots, copy=True)
    with pytest.raises(ValueError, match='cannot embed') as exc:
        _split_parents(processor, roots, [1, 1, 1])
    assert calls[0] == ['first', 'bad', 'last']
    assert [node.number for node in exc.value._lazyllm_successful_nodes] == [1, 2, 3]
    stored = {node.uid: node for node in processor.store.get_nodes(group='chunks')}
    assert set(stored) == {'first-0', 'bad-0', 'last-0'}
    assert 'dense' not in stored['bad-0'].embedding
    for uid in ('first-0', 'last-0'):
        assert stored[uid].embedding['dense'] == [1.0, 2.0]


def test_same_document_id_in_different_kbs_never_shares_a_write():
    processor = _chunk_processor()
    roots = [_root(uid) for uid in ('first', 'second', 'third')]
    roots[2].global_metadata[RAG_KB_ID] = 'kb-2'
    processor.store.update_nodes(roots, copy=True)
    with patch.object(processor.store, 'update_nodes', wraps=processor.store.update_nodes) as write:
        _split_parents(processor, roots, [1, 1, 1])
    assert [[n.global_metadata[RAG_KB_ID] for n in call.args[0]]
            for call in write.call_args_list] == [['kb-1', 'kb-1'], ['kb-2']]


def test_fill_missing_reads_prior_parent_writes_and_keeps_existing_order():
    processor = _chunk_processor()
    first, second = _root('first'), _root('second')
    processor.store.update_nodes([first, second], copy=True)
    nodes = _split_parents(processor, [first, first, second], [1, 1], only_missing=True)
    assert [node.uid for node in nodes] == ['first-0', 'first-0', 'second-0']
    assert sorted(node.uid for node in processor.store.get_nodes(group='chunks')) == ['first-0', 'second-0']


def _fault_groups(split):
    from lazyllm.tools.rag.transform import TransformArgs

    return {
        LAZY_ROOT_NAME: {'parent': None, 'transform': None},
        'chunks': {'parent': LAZY_ROOT_NAME, 'transform': TransformArgs(f=split), 'signature': 'v1'},
    }


def _sqlite_processor(path):
    from lazyllm.tools.rag.store.segment.sqlite_store import SQLiteStore

    store = _DocumentStore(store=SQLiteStore(db_path=str(path)))
    store.activate_group([LAZY_ROOT_NAME, 'chunks'])
    return _Processor(store)


def _partial_write(processor, groups):
    roots = [_root('first'), _root('second')]
    roots[0].content = 'same|middle|same'
    roots[1].content = 'other'
    processor.store.update_nodes(processor._set_nodes_number(roots), copy=True)
    upsert = processor.store.seg_impl.upsert
    attempts = []

    def fail_middle(collection_name, data):
        if any(row['content'] == 'middle' for row in data):
            attempts.append(len(data))
            assert upsert(collection_name, [row for row in data if row['content'] != 'middle'])
            return False
        return upsert(collection_name, data)

    with patch.object(processor.store.seg_impl, 'upsert', side_effect=fail_middle):
        with pytest.raises(RuntimeError, match='upsert'):
            processor._create_nodes_impl(roots, 'chunks', groups, skip_embedding=True)
    assert attempts == [4, 3]
    partial = processor.store.get_nodes(group='chunks', sort_by_number=True)
    assert [n.text for n in partial] == ['same', 'same', 'other']
    return [n.uid for n in partial]


def _recover(processor, groups, level='chunked'):
    processor.reparse('chunks', groups, doc_ids=['doc-1'], kb_id='kb-1',
                      processing_level=level, strategy='slice_missing')
    return processor.store.get_nodes(group='chunks', sort_by_number=True)


def test_slice_missing_recovers_only_lost_sibling_after_reopen(tmp_path):
    calls = []

    def split(text):
        calls.append(text)
        return text.split('|')

    path = tmp_path / 'partial.sqlite'
    groups = _fault_groups(split)
    existing = _partial_write(_sqlite_processor(path), groups)
    calls.clear()
    recovered = _recover(_sqlite_processor(path), groups)
    assert [n.text for n in recovered] == ['same', 'middle', 'same', 'other']
    assert [n.number for n in recovered] == [1, 2, 3, 4]
    assert [n.uid for n in recovered if n.text != 'middle'] == existing
    assert calls == ['same|middle|same']
    repeated = _recover(_sqlite_processor(path), groups)
    assert [n.uid for n in repeated] == [n.uid for n in recovered]
    assert calls == ['same|middle|same']


def test_slice_missing_rejects_changed_slices_without_blending_versions(tmp_path):
    path = tmp_path / 'partial.sqlite'
    existing = _partial_write(_sqlite_processor(path), _fault_groups(lambda text: text.split('|')))
    processor = _sqlite_processor(path)
    with pytest.raises(RuntimeError, match='incompatible'):
        _recover(processor, _fault_groups(lambda text: ['same', 'changed', 'same']))
    retained = processor.store.get_nodes(group='chunks', sort_by_number=True)
    assert [n.uid for n in retained] == existing
    assert [n.number for n in retained] == [1, 3, 4]


def test_slice_missing_preserves_vectors_and_hides_recovery_metadata():
    calls = []

    def embed(text):
        calls.append(text)
        return [1.0, 2.0]

    store = _DocumentStore(store=MapStore(), embed={'dense': embed}, group_embed_keys={'chunks': {'dense'}})
    store.activate_group([LAZY_ROOT_NAME, 'chunks'])
    processor = _Processor(store)
    groups = _fault_groups(lambda text: text.split('|'))
    _partial_write(processor, groups)
    survivors = store.get_nodes(group='chunks')
    for child in survivors:
        child.embedding = {'dense': [3.0, 4.0]}
    store.update_nodes(survivors, copy=True)
    recovered = _recover(_Processor(store), groups, 'indexed')
    assert len(calls) == 1 and calls[0].endswith('middle')
    assert 'lazyllm_store_num: 2' in calls[0]
    assert '_lazyllm_slice' not in calls[0]
    assert all('_lazyllm_slice_v1' not in child.metadata for child in recovered)
    segments, total = store.get_segments(group='chunks', sort_by_number=True, return_total=True)
    assert total == 4 and '_lazyllm_slice' not in str(segments)
    assert [child.embedding['dense'] for child in recovered] == [[3, 4], [1, 2], [3, 4], [3, 4]]


def test_slice_missing_preserves_unmarked_legacy_siblings(tmp_path):
    processor = _sqlite_processor(tmp_path / 'old.sqlite')
    root = _root()
    processor.store.update_nodes([root], copy=True)
    old = [DocNode(uid=uid, text=uid, group='chunks', parent=root) for uid in ('left', 'right')]
    processor.store.update_nodes(processor._set_nodes_number(old), copy=True)
    groups = _fault_groups(lambda text: pytest.fail('legacy rows cannot prove a gap'))
    assert [n.uid for n in _recover(processor, groups)] == ['left', 'right']


def test_projected_keyword_rows_hide_slice_state_without_mutating_storage(tmp_path):
    processor = _sqlite_processor(tmp_path / 'partial.sqlite')
    groups = _fault_groups(lambda text: text.split('|'))
    _partial_write(processor, groups)
    processor.store.update_doc_meta('doc-1', {'file_name': 'paper.pdf'}, kb_id='kb-1')
    raw = processor.store._get_segments(group='chunks', sort_by_number=True)[0]
    projected = {'meta': raw['meta'], 'content': raw['content']}
    with patch.object(processor.store.seg_impl, 'keyword_search', return_value=[projected]):
        result = processor.store.keyword_search('chunks', 'same')
    assert set(result[0]) == {'meta', 'content'}
    assert '_lazyllm_slice_v1' not in result[0]['meta']
    assert '_lazyllm_slice_v1' in projected['meta']
    assert len(_recover(processor, groups)) == 4


@pytest.mark.parametrize('legacy_first', [True, False])
def test_slice_missing_rejects_mixed_legacy_and_marked_siblings(legacy_first):
    legacy = DocNode(text='legacy')
    marked = DocNode(text='marked')
    marked._slice_marker = [1, 2, 'a' * 64]
    siblings = [legacy, marked] if legacy_first else [marked, legacy]
    with pytest.raises(RuntimeError, match='incompatible stored slices'):
        _Processor._incomplete_slices(siblings)
