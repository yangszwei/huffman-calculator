#!/usr/bin/env python3
"""
Huffman coding + entropy

Steps:
1) Read text from input.txt
2) Clean text (letters only, lowercase)
3) Build Huffman codes + frequency table
4) Plot Huffman tree using matplotlib
"""

import re
import math
import heapq
import matplotlib.pyplot as plt
from functools import lru_cache
from collections import Counter, namedtuple


# -------------------------
# Constants
# -------------------------

ENGLISH_FREQ = {
    "A": 8.167, "B": 1.492, "C": 2.782, "D": 4.253, "E": 12.702,
    "F": 2.228, "G": 2.015, "H": 6.094, "I": 6.966, "J": 0.153,
    "K": 0.772, "L": 4.025, "M": 2.406, "N": 6.749, "O": 7.507,
    "P": 1.929, "Q": 0.095, "R": 5.987, "S": 6.327, "T": 9.056,
    "U": 2.758, "V": 0.978, "W": 2.360, "X": 0.150, "Y": 1.974,
    "Z": 0.074,
}


# -------------------------
# Core Huffman logic
# -------------------------

def clean(text: str) -> str:
    """Return only lowercase A–Z characters."""
    return re.sub(r"[^A-Za-z]", "", text).lower()


class Node(namedtuple("NodeBase", ["freq", "char", "left", "right"])):
    """Huffman tree node."""

    def __lt__(self, other):
        return self.freq < other.freq


def build_tree(counts: Counter) -> Node:
    """Build Huffman tree from character counts."""
    heap = [Node(freq=c, char=ch, left=None, right=None) for ch, c in counts.items()]
    heapq.heapify(heap)
    if len(heap) == 1:  # edge case, 1 symbol
        n = heapq.heappop(heap)
        return Node(freq=n.freq, char=None, left=n, right=None)

    while len(heap) > 1:
        a = heapq.heappop(heap)
        b = heapq.heappop(heap)
        heapq.heappush(heap, Node(freq=a.freq + b.freq, char=None, left=a, right=b))

    return heap[0]


def build_codes(node, prefix="", table=None):
    """Return dict mapping char -> Huffman bitstring."""
    if table is None:
        table = {}
    if node.char is not None:
        table[node.char] = prefix or "0"
        return table
    if node.left:
        build_codes(node.left, prefix + "0", table)
    if node.right:
        build_codes(node.right, prefix + "1", table)
    return table


# -------------------------
# Entropy
# -------------------------

def entropy_from_counts(counts: Counter) -> float:
    total = sum(counts.values())
    return -sum((c / total) * math.log2(c / total) for c in counts.values())

def entropy_english() -> float:
    return -sum((p / 100) * math.log2(p / 100) for p in ENGLISH_FREQ.values())


def total_entropy_against_english(counts):
    """Total entropy using English reference frequency for each character."""
    total = 0.0
    for ch, count in counts.items():
        p = ENGLISH_FREQ[ch.upper()] / 100.0
        total += count * (-math.log2(p))
    return total


# -------------------------
# Tree layout
# -------------------------

@lru_cache(None)
def count_leaves(node) -> int:
    """Number of leaves (actual characters) under this node."""
    if node.char is not None:
        return 1
    return count_leaves(node.left) + count_leaves(node.right)


def get_positions(node, x=0, y=0, pos=None):
    """Recursively assign x based on subtree leaf counts (no overlap)."""
    if pos is None:
        pos = {}

    pos[node] = (x, -y)

    if node.left and node.right:
        left_w  = count_leaves(node.left)
        right_w = count_leaves(node.right)

        # dynamic spacing
        get_positions(node.left,  x - right_w, y + 1, pos)
        get_positions(node.right, x + left_w,  y + 1, pos)

    elif node.left:
        get_positions(node.left, x, y + 1, pos)

    elif node.right:
        get_positions(node.right, x, y + 1, pos)

    return pos


def plot_tree(root):
    """Draw non-overlapping Huffman tree using only matplotlib."""
    pos = get_positions(root)

    fig, ax = plt.subplots(figsize=(10, 6))

    def draw(node):
        x, y = pos[node]
        label = f"{node.char}:{node.freq}" if node.char else f"*:{node.freq}"

        ax.text(
            x, y, label,
            ha="center", va="center",
            bbox=dict(boxstyle="round", fc="white", ec="black")
        )

        if node.left:
            x2, y2 = pos[node.left]
            ax.plot([x, x2], [y, y2], color="black")
            draw(node.left)
        if node.right:
            x2, y2 = pos[node.right]
            ax.plot([x, x2], [y, y2], color="black")
            draw(node.right)

    draw(root)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


# -------------------------
# Main
# -------------------------

if __name__ == "__main__":
    # read input
    with open("input.txt", "r", encoding="utf-8") as f:
        raw = f.read()

    text = clean(raw)
    counts = Counter(text)

    if not counts:
        print("No letters found in input.txt.")
        raise SystemExit

    # build Huffman tree
    root = build_tree(counts)
    codes = build_codes(root)

    # frequency table
    print("=== Frequency & Huffman Codes ===")
    total = sum(counts.values())
    for ch in sorted(counts):
        p = counts[ch] / total
        print(f"{ch}: count={counts[ch]:3d}, p={p:6.4f}, code={codes[ch]}")

    # entropy
    h_bits_ref = entropy_english()
    h_total_ref = total_entropy_against_english(counts)

    print("\n=== Entropy (Reference English Distribution) ===")
    print(f"H(text)    = {entropy_from_counts(counts):.4f} bits/symbol")
    print(f"H(english) = {h_bits_ref:.4f} bits/symbol")
    print(f"Total entropy = {h_total_ref:.4f} bits")

    # plot tree
    print("\n=== Plotting Smart Huffman Tree ===")
    plot_tree(root)
