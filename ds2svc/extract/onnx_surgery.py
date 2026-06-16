"""Small, dependency-light ONNX graph-surgery helpers used by the extractors.

We deliberately avoid onnxsim/onnxoptimizer here: the operations we need
(rename an I/O tensor, rewire a tensor's consumers, dead-node/initializer prune)
are simple, and keeping them explicit makes the extraction auditable.
"""
from __future__ import annotations

from typing import Iterable, Optional

import onnx


def rename_tensor(graph: onnx.GraphProto, old: str, new: str) -> int:
    """Rename every occurrence of tensor ``old`` to ``new`` across the graph
    (graph inputs/outputs, node inputs/outputs, value_info). Returns #refs changed."""
    n = 0
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.name == old:
            vi.name = new
            n += 1
    for node in graph.node:
        for i, t in enumerate(node.input):
            if t == old:
                node.input[i] = new
                n += 1
        for i, t in enumerate(node.output):
            if t == old:
                node.output[i] = new
                n += 1
    return n


def rewire_consumers(graph: onnx.GraphProto, old: str, new: str,
                     limit_to: Optional[Iterable[onnx.NodeProto]] = None) -> int:
    """Make consumers of tensor ``old`` consume ``new`` instead (producers untouched).

    Returns the number of input references rewired.
    """
    targets = list(limit_to) if limit_to is not None else graph.node
    n = 0
    for node in targets:
        for i, t in enumerate(node.input):
            if t == old:
                node.input[i] = new
                n += 1
    return n


def producer_map(graph: onnx.GraphProto) -> dict[str, onnx.NodeProto]:
    return {o: node for node in graph.node for o in node.output}


def prune_to_outputs(graph: onnx.GraphProto) -> tuple[int, int]:
    """Keep only nodes/initializers/inputs reachable backwards from graph outputs.

    Returns ``(nodes_removed, initializers_removed)``. Node order (already
    topological) is preserved among survivors.
    """
    prod = producer_map(graph)
    init_names = {i.name for i in graph.initializer}
    input_names = {vi.name for vi in graph.input}

    keep_node_ids: set[int] = set()
    stack: list[str] = [o.name for o in graph.output]
    seen_tensors: set[str] = set()
    while stack:
        t = stack.pop()
        if t in seen_tensors:
            continue
        seen_tensors.add(t)
        node = prod.get(t)
        if node is None:
            continue  # graph input / initializer
        if id(node) in keep_node_ids:
            continue
        keep_node_ids.add(id(node))
        for i in node.input:
            if i:
                stack.append(i)

    survivors = [n for n in graph.node if id(n) in keep_node_ids]
    n_removed = len(graph.node) - len(survivors)

    used: set[str] = set()
    for n in survivors:
        used.update(t for t in n.input if t)

    keep_init = [i for i in graph.initializer if i.name in used]
    i_removed = len(graph.initializer) - len(keep_init)
    keep_inputs = [vi for vi in graph.input if vi.name in used or vi.name in input_names and vi.name in used]
    # always keep declared graph inputs that survive as used; drop orphaned ones
    keep_inputs = [vi for vi in graph.input if vi.name in used]

    del graph.node[:]
    graph.node.extend(survivors)
    del graph.initializer[:]
    graph.initializer.extend(keep_init)
    del graph.input[:]
    graph.input.extend(keep_inputs)
    # value_info is advisory; drop stale entries (runtime re-infers shapes)
    keep_vi = [v for v in graph.value_info if v.name in used or v.name in seen_tensors]
    del graph.value_info[:]
    graph.value_info.extend(keep_vi)

    return n_removed, i_removed


def node_attr(node: onnx.NodeProto, name: str, default=None):
    for a in node.attribute:
        if a.name == name:
            if a.type == a.STRING:
                return a.s.decode()
            if a.type == a.INT:
                return a.i
            if a.type == a.FLOAT:
                return a.f
            if a.ints:
                return list(a.ints)
    return default
