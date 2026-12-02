"""The graph on its own, without a runtime: the graph file, validation, start conditions, and what a running
graph lets a file change.

Graphs are written as the main agent writes them, in the graph file's format (emerge.graph-spec/v1), over the
test node types (tests/nodes.py).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from emerge.exceptions import GraphValidationError
from emerge.graph import (
    Graph,
    GraphBuilder,
    IssueCode,
    NodeLocator,
    NodeRegistry,
    StartEdge,
    StartSource,
    StartStatus,
    apply_graph_spec,
    dumps_graph_spec,
    graph_from_graph_spec,
    graph_spec_from_graph,
    loads_graph_spec,
    start_status,
    validate,
)

from tests.nodes import NODES


@pytest.fixture
def registry() -> NodeRegistry:
    registry = NodeRegistry()
    for cls in NODES:
        registry.register(cls, NodeLocator(origin="module", module=cls.__module__))
    return registry


def spec(nodes: dict[str, Any], graph_version: int | None = None) -> str:
    """A graph file holding `nodes`."""
    return json.dumps({"format": "emerge.graph-spec/v1", "graph_version": graph_version, "nodes": nodes})


def node(node_type: str, after: dict[str, str] | None = None, **fields: Any) -> dict[str, Any]:
    """A node of a graph file; `after` maps the nodes it waits for to the outcome it waits for."""
    entry = {"type": node_type, "description": f"a {node_type}", **fields}
    if after is not None:
        entry["start_when"] = {"any_of": [{"all_of": after}]}
    return entry


# A producer feeding a consumer that starts once the producer is done, and a check after the consumer, however it ends.
PIPELINE = {
    "produce": node("test_producer", params={"value": 7}),
    "consume": node("test_consumer", after={"produce": "done"}, inputs={"value": "produce.value"}),
    "check": node("test_step", after={"consume": "*"}),
}


def codes(graph: Graph, registry: NodeRegistry) -> list[IssueCode]:
    return [issue.code for issue in validate(graph, registry).errors]


def test_a_graph_file_becomes_a_graph_and_back(registry: NodeRegistry) -> None:
    graph = graph_from_graph_spec(loads_graph_spec(spec(PIPELINE)), registry)
    assert codes(graph, registry) == []
    assert graph.node_ids() == ("produce", "consume", "check")
    written = dumps_graph_spec(graph_spec_from_graph(graph))
    assert graph_from_graph_spec(loads_graph_spec(written), registry) == graph


def test_a_file_naming_a_node_it_lacks_is_refused() -> None:
    with pytest.raises(GraphValidationError, match="reads 'gone.value'"):
        loads_graph_spec(spec({"consume": node("test_consumer", inputs={"value": "gone.value"})}))


@pytest.mark.parametrize(
    ("nodes", "code"),
    [
        ({"main_agent": node("test_step")}, IssueCode.RESERVED_ID),
        ({"a": node("no_such_type")}, IssueCode.UNKNOWN_TYPE),
        ({"a": node("test_producer", params={"value": "seven"})}, IssueCode.PARAM_INVALID),
        ({"a": node("test_step"), "b": node("test_step", after={"a": "maybe"})}, IssueCode.START_UNKNOWN_OUTCOME),
        (
            {"a": node("test_step", after={"b": "done"}), "b": node("test_step", after={"a": "done"})},
            IssueCode.START_CYCLE,
        ),
    ],
)
def test_validation_names_what_is_wrong(registry: NodeRegistry, nodes: dict[str, Any], code: IssueCode) -> None:
    assert code in codes(unvalidated(nodes, registry), registry)


def unvalidated(nodes: dict[str, Any], registry: NodeRegistry) -> Graph:
    """The graph `nodes` describe, built without validating it, so what validation finds can be looked at."""
    builder = GraphBuilder(registry)
    for node_id, entry in nodes.items():
        conditions = entry.get("start_when", {"any_of": []})["any_of"]
        edges = [
            StartEdge(sources=tuple(StartSource(node=source, outcome=None if outcome == "*" else outcome)
                                    for source, outcome in condition["all_of"].items()))
            for condition in conditions
        ]
        builder.add_node(node_id, entry["type"], params=entry.get("params"), start_edges=edges,
                         description=entry["description"])
    return builder.build_unvalidated_graph()


def test_start_conditions_follow_the_outcomes(registry: NodeRegistry) -> None:
    graph = graph_from_graph_spec(loads_graph_spec(spec(PIPELINE)), registry)
    assert start_status(graph, {}) == {
        "produce": StartStatus.READY, "consume": StartStatus.WAITING, "check": StartStatus.WAITING,
    }
    assert start_status(graph, {"produce": "done"})["consume"] is StartStatus.READY
    # A producer that ended without an outcome (stopped, crashed) fires nothing, and nothing behind it can start.
    assert start_status(graph, {"produce": None}) == {"consume": StartStatus.NEVER, "check": StartStatus.NEVER}


def test_an_ended_node_stays_in_the_graph(registry: NodeRegistry) -> None:
    graph = graph_from_graph_spec(loads_graph_spec(spec(PIPELINE)), registry)
    without = {key: value for key, value in PIPELINE.items() if key != "produce"}
    with pytest.raises(GraphValidationError):
        apply_graph_spec(graph, spec(without, graph.version), registry, states={"produce": "finished"})
    # Not started yet, it can go.
    removed = apply_graph_spec(graph, spec({"check": node("test_step")}, graph.version), registry)
    assert "produce" not in removed.node_ids()


def test_new_params_for_a_started_node_run_it_again_as_a_new_instance(registry: NodeRegistry) -> None:
    graph = graph_from_graph_spec(loads_graph_spec(spec(PIPELINE)), registry)
    changed = {**PIPELINE, "produce": node("test_producer", params={"value": 8})}
    patched = apply_graph_spec(graph, spec(changed, graph.version), registry, states={"produce": "running"})
    assert patched.version == graph.version + 1
    assert patched.node("produce").instance_id != graph.node("produce").instance_id
    assert patched.node("consume").instance_id == graph.node("consume").instance_id


def test_a_file_written_from_an_older_version_is_refused(registry: NodeRegistry) -> None:
    graph = graph_from_graph_spec(loads_graph_spec(spec(PIPELINE)), registry)
    patched = apply_graph_spec(graph, spec({**PIPELINE, "extra": node("test_step")}, graph.version), registry)
    with pytest.raises(GraphValidationError, match="graph version"):
        apply_graph_spec(patched, spec(PIPELINE, graph.version), registry)


def test_a_file_that_changes_nothing_gives_the_graph_back(registry: NodeRegistry) -> None:
    graph = graph_from_graph_spec(loads_graph_spec(spec(PIPELINE)), registry)
    assert apply_graph_spec(graph, spec(PIPELINE, graph.version), registry) is graph
