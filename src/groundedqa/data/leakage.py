"""Cross-split leakage audit.

Four checks, from strict to fuzzy:
1. the same source ID appears in more than one split;
2. byte-identical images (same SHA-256) appear in more than one split under different IDs;
3. content checks: named rules that identify the same chart re-rendered with different bytes,
   such as an identical normalized data table. Key-based rules go through `audit(content=...)`;
   rules that compare pairs add their groups with `LeakageReport.add_groups`;
4. perceptually near-identical images (small dHash distance) appear in more than one split.

Checks 1-3 are hard leaks and feed `exclusions`. Check 4 only lists candidates for review: charts
made from the same template look alike, so on ChartQA it flags many different charts.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from groundedqa.images import hamming
from groundedqa.schema import Example


@dataclass
class LeakageReport:
    n_examples: dict[str, int]
    n_sources: dict[str, int]
    shared_source_ids: list[str] = field(default_factory=list)
    shared_digests: list[dict] = field(default_factory=list)
    shared_content: list[dict] = field(default_factory=list)
    near_duplicates: list[dict] = field(default_factory=list)
    near_dup_threshold: int | None = None
    near_dup_hash_bits: int | None = None

    def add_groups(self, check: str, groups: Iterable[Iterable[str]]) -> None:
        """Record `<split>:<source_id>` groups found by `check`, keeping cross-split ones."""
        for g in groups:
            members = sorted(set(g))
            if len({m.split(":", 1)[0] for m in members}) > 1:
                self.shared_content.append({"check": check, "members": members})

    @property
    def clean(self) -> bool:
        """No hard leaks. Near-duplicates need review and do not count here."""
        return not (self.shared_source_ids or self.shared_digests or self.shared_content)

    def to_dict(self) -> dict:
        return {
            "clean": self.clean,
            "n_examples": self.n_examples,
            "n_sources": self.n_sources,
            "shared_source_ids": {
                "count": len(self.shared_source_ids),
                "items": self.shared_source_ids,
            },
            "shared_digests": {"count": len(self.shared_digests), "items": self.shared_digests},
            "shared_content": {"count": len(self.shared_content), "items": self.shared_content},
            "near_duplicates": {
                "count": len(self.near_duplicates),
                "threshold_bits": self.near_dup_threshold,
                "hash_bits": self.near_dup_hash_bits,
                "items": self.near_duplicates,
            },
        }


def audit(
    examples: Iterable[Example],
    perceptual: dict[str, int] | None = None,
    threshold: int = 6,
    hash_bits: int = 256,
    content: dict[str, dict[str, str]] | None = None,
) -> LeakageReport:
    """Audit splits.

    `perceptual` maps source_id -> dHash for the near-duplicate check. `content` maps a check name
    to {source_id: key}; sources in different splits that share a key are the same content.
    """
    n_examples: dict[str, int] = defaultdict(int)
    splits_by_source: dict[str, set[str]] = defaultdict(set)
    sources_by_digest: dict[str, set[tuple[str, str]]] = defaultdict(set)
    split_of_source: dict[str, str] = {}

    for ex in examples:
        n_examples[ex.split] += 1
        splits_by_source[ex.source_id].add(ex.split)
        sources_by_digest[ex.image_sha256].add((ex.split, ex.source_id))
        split_of_source.setdefault(ex.source_id, ex.split)

    n_sources: dict[str, int] = defaultdict(int)
    for splits in splits_by_source.values():
        for s in splits:
            n_sources[s] += 1

    report = LeakageReport(n_examples=dict(n_examples), n_sources=dict(n_sources))
    report.shared_source_ids = sorted(s for s, sp in splits_by_source.items() if len(sp) > 1)
    for digest, members in sorted(sources_by_digest.items()):
        if len({split for split, _ in members}) > 1:
            report.shared_digests.append(
                {"sha256": digest, "members": sorted(f"{sp}:{sid}" for sp, sid in members)}
            )

    for check, keys in (content or {}).items():
        by_key: dict[str, set[str]] = defaultdict(set)
        for sid, key in keys.items():
            if sid in split_of_source:
                by_key[key].add(f"{split_of_source[sid]}:{sid}")
        report.add_groups(check, (by_key[k] for k in sorted(by_key)))

    if perceptual:
        report.near_dup_threshold = threshold
        report.near_dup_hash_bits = hash_bits
        report.near_duplicates = _near_duplicates(perceptual, split_of_source, threshold, hash_bits)
    return report


def _near_duplicates(
    hashes: dict[str, int], split_of: dict[str, str], threshold: int, hash_bits: int
) -> list[dict]:
    """Cross-split pairs within `threshold` bits, found with banded lookup.

    The hash is cut into `threshold + 1` bands; by the pigeonhole principle, two hashes within
    `threshold` bits agree exactly on at least one band, so only those pairs are compared.
    """
    n_bands = threshold + 1
    band_bits = hash_bits // n_bands
    mask = (1 << band_bits) - 1
    buckets: dict[tuple[int, int], list[str]] = defaultdict(list)
    for sid, h in hashes.items():
        if sid not in split_of:
            continue
        for b in range(n_bands):
            buckets[(b, (h >> (b * band_bits)) & mask)].append(sid)

    seen: set[tuple[str, str]] = set()
    pairs = []
    for members in buckets.values():
        if len(members) < 2:
            continue
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                if split_of[a] == split_of[b]:
                    continue
                la, lb = sorted((f"{split_of[a]}:{a}", f"{split_of[b]}:{b}"))
                if (la, lb) in seen:
                    continue
                seen.add((la, lb))
                d = hamming(hashes[a], hashes[b])
                if d <= threshold:
                    pairs.append({"a": la, "b": lb, "distance": d})
    return sorted(pairs, key=lambda p: (p["distance"], p["a"], p["b"]))


def exclusions(
    report: LeakageReport, keep_order: tuple[str, ...] = ("test", "val", "train")
) -> dict:
    """Resolve hard leaks by keeping the copy in the highest-priority split.

    The default keeps official test intact (results stay comparable with published numbers) and
    removes duplicates from val and train. Returns `{"<split>:<source_id>": reason}`.
    """
    rank = {s: i for i, s in enumerate(keep_order)}
    out: dict[str, str] = {}
    groups = [("same_image_bytes", g["members"]) for g in report.shared_digests]
    groups += [(g["check"], g["members"]) for g in report.shared_content]
    for reason, members in groups:
        keep = min(rank[m.split(":", 1)[0]] for m in members)
        for m in members:
            if rank[m.split(":", 1)[0]] > keep and m not in out:
                out[m] = f"{reason} as {keep_order[keep]}"
    if report.shared_source_ids:
        raise ValueError(
            f"source IDs present in several splits cannot be resolved per split: "
            f"{report.shared_source_ids[:5]}"
        )
    return dict(sorted(out.items()))
