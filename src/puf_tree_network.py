"""
PUFTreeNetwork: tree topology of PUF nodes for multi-chiplet communication.

Topology
--------
Chiplets are assigned to leaf nodes in a complete binary tree of PUF nodes.
A session between chiplet_i and chiplet_j is served by their Lowest Common
Ancestor (LCA) PUF node.  This mirrors the physical layout: local chiplet pairs
share a close PUF; cross-cluster pairs escalate to a higher-level PUF.

Example (8 chiplets, 7 PUF nodes):

                   puf_root
                  /        \\
            puf_0            puf_1
           /     \\          /     \\
      puf_00  puf_01   puf_10  puf_11
      C0,C1   C2,C3    C4,C5   C6,C7

Building the tree
-----------------
    net = PUFTreeNetwork.build(
        env, num_chiplets=8,
        puf_factory=lambda env, node_id: PUFNode(env, node_id, SiPhPUFModel()),
    )

Routing
-------
    node = net.route(chiplet_a_id, chiplet_b_id)  # returns PUFNode
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Tuple

import simpy

from .puf_node import PUFNode
from .siph_puf_model import SiPhPUFModel


# ---------------------------------------------------------------------------
# Internal tree node (structural, not the PUF resource itself)
# ---------------------------------------------------------------------------

class _TreeNode:
    __slots__ = ("node_id", "puf_node", "left", "right", "parent",
                 "leaf_indices")

    def __init__(self, node_id: str, puf_node: PUFNode) -> None:
        self.node_id = node_id
        self.puf_node = puf_node
        self.left: Optional[_TreeNode] = None
        self.right: Optional[_TreeNode] = None
        self.parent: Optional[_TreeNode] = None
        self.leaf_indices: List[int] = []   # chiplet IDs served by this subtree


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class PUFTreeNetwork:
    """
    Binary tree of PUFNodes.

    Parameters
    ----------
    env : simpy.Environment
    num_chiplets : int
        Must be a power of two, or will be rounded up to the next power of two.
    puf_factory : Callable[[simpy.Environment, str], PUFNode]
        Called once per tree node to create the PUFNode.
        Signature: (env, node_id) -> PUFNode
    """

    def __init__(
        self,
        env: simpy.Environment,
        num_chiplets: int,
        puf_factory: Callable[[simpy.Environment, str], PUFNode],
    ) -> None:
        self.env = env
        # Round up to next power of two so the tree is complete
        self._n_leaves = 1 << math.ceil(math.log2(max(num_chiplets, 2)))
        self.num_chiplets = num_chiplets
        self._puf_factory = puf_factory

        # Build tree
        self._root: _TreeNode = self._build_tree("root", 0, self._n_leaves - 1)

        # Index: chiplet_id -> leaf _TreeNode
        self._chiplet_to_leaf: Dict[int, _TreeNode] = {}
        self._assign_chiplets(self._root)

        # Flat map: node_id -> PUFNode (for stats)
        self.nodes: Dict[str, PUFNode] = {}
        self._collect_nodes(self._root)

    # ------------------------------------------------------------------
    # Tree construction
    # ------------------------------------------------------------------

    def _build_tree(self, node_id: str, lo: int, hi: int) -> _TreeNode:
        puf = self._puf_factory(self.env, node_id)
        tn = _TreeNode(node_id, puf)
        if lo == hi:
            # Leaf: serves chiplet lo
            tn.leaf_indices = [lo]
            return tn
        mid = (lo + hi) // 2
        left_id = f"{node_id}_L"
        right_id = f"{node_id}_R"
        tn.left = self._build_tree(left_id, lo, mid)
        tn.right = self._build_tree(right_id, mid + 1, hi)
        tn.left.parent = tn
        tn.right.parent = tn
        # Collect leaf indices from children
        tn.leaf_indices = tn.left.leaf_indices + tn.right.leaf_indices
        return tn

    def _assign_chiplets(self, node: _TreeNode) -> None:
        if node.left is None:  # leaf
            chiplet_id = node.leaf_indices[0]
            if chiplet_id < self.num_chiplets:
                self._chiplet_to_leaf[chiplet_id] = node
            return
        self._assign_chiplets(node.left)
        self._assign_chiplets(node.right)

    def _collect_nodes(self, node: _TreeNode) -> None:
        self.nodes[node.node_id] = node.puf_node
        if node.left:
            self._collect_nodes(node.left)
        if node.right:
            self._collect_nodes(node.right)

    # ------------------------------------------------------------------
    # LCA routing
    # ------------------------------------------------------------------

    def _ancestors(self, leaf: _TreeNode) -> List[_TreeNode]:
        path: List[_TreeNode] = []
        cur: Optional[_TreeNode] = leaf
        while cur is not None:
            path.append(cur)
            cur = cur.parent
        return path  # leaf → root

    def route(self, chiplet_a: int, chiplet_b: int) -> PUFNode:
        """
        Return the PUFNode at the LCA of chiplet_a and chiplet_b.

        For a local pair (same leaf cluster), returns the leaf PUF.
        For cross-cluster pairs, returns the appropriate internal node PUF.
        """
        if chiplet_a not in self._chiplet_to_leaf:
            raise ValueError(f"chiplet_a={chiplet_a} not in network")
        if chiplet_b not in self._chiplet_to_leaf:
            raise ValueError(f"chiplet_b={chiplet_b} not in network")

        leaf_a = self._chiplet_to_leaf[chiplet_a]
        leaf_b = self._chiplet_to_leaf[chiplet_b]

        if leaf_a is leaf_b:
            return leaf_a.puf_node

        ancestors_a = set(id(n) for n in self._ancestors(leaf_a))
        for node in self._ancestors(leaf_b):
            if id(node) in ancestors_a:
                return node.puf_node

        # Fallback: root
        return self._root.puf_node

    def get_all_stats(self) -> List[dict]:
        return [puf.get_stats() for puf in self.nodes.values()]

    # ------------------------------------------------------------------
    # Alternative constructor
    # ------------------------------------------------------------------

    @classmethod
    def build(
        cls,
        env: simpy.Environment,
        num_chiplets: int,
        puf_model_factory: Optional[Callable[[], SiPhPUFModel]] = None,
        puf_capacity: int = 1,
    ) -> "PUFTreeNetwork":
        """
        Convenience builder.  Each tree node gets its own SiPhPUFModel instance
        (unique PUF device per node, modelling physical distinctness).

        Parameters
        ----------
        puf_model_factory : callable or None
            Returns a new SiPhPUFModel each time it is called.
            Defaults to ``lambda: SiPhPUFModel()``.
        puf_capacity : int
            Parallel session capacity per PUF node (optical switch ports).
        """
        if puf_model_factory is None:
            puf_model_factory = SiPhPUFModel

        def _factory(env: simpy.Environment, node_id: str) -> PUFNode:
            return PUFNode(env, node_id, puf_model_factory(), capacity=puf_capacity)

        return cls(env, num_chiplets, _factory)

    def __repr__(self) -> str:
        return (
            f"PUFTreeNetwork(chiplets={self.num_chiplets}, "
            f"puf_nodes={len(self.nodes)})"
        )
