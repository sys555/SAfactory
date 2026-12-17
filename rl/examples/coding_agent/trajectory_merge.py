"""Collapse native coding-agent fork samples into one trajectory sample."""

from __future__ import annotations

import copy
from typing import Any


def _common_prefix_length(left: list[int], right: list[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def _find_subsequence(haystack: list[int], needle: list[int], start: int) -> int:
    """Return the first exact match using KMP, or -1 when no match exists."""
    if not needle:
        return max(0, start)

    prefix = [0] * len(needle)
    matched = 0
    for index in range(1, len(needle)):
        while matched and needle[index] != needle[matched]:
            matched = prefix[matched - 1]
        if needle[index] == needle[matched]:
            matched += 1
            prefix[index] = matched

    matched = 0
    for index in range(max(0, start), len(haystack)):
        while matched and haystack[index] != needle[matched]:
            matched = prefix[matched - 1]
        if haystack[index] == needle[matched]:
            matched += 1
            if matched == len(needle):
                return index - len(needle) + 1
    return -1


def _trained_spans(sample: Any):
    tokens = list(sample.tokens or [])
    response_length = min(int(sample.response_length or 0), len(tokens))
    response_start = len(tokens) - response_length
    mask = list(sample.loss_mask) if sample.loss_mask is not None else [1] * response_length
    if len(mask) != response_length:
        raise ValueError(
            f"loss mask length {len(mask)} does not match response length {response_length}"
        )
    log_probs = (
        list(sample.rollout_log_probs)
        if sample.rollout_log_probs is not None
        else [0.0] * response_length
    )
    if len(log_probs) != response_length:
        raise ValueError(
            f"rollout log-prob length {len(log_probs)} does not match response length {response_length}"
        )

    index = 0
    while index < response_length:
        if not mask[index]:
            index += 1
            continue
        end = index + 1
        while end < response_length and mask[end]:
            end += 1
        yield (
            response_start + index,
            tokens[response_start + index : response_start + end],
            log_probs[index:end],
        )
        index = end


def merge_trajectory_samples(samples: list[Any]) -> Any:
    """Return one Sample for one sandbox episode.

    The native trajectory manager may emit multiple Samples when chat-template
    replay causes token drift. The last/deepest Sample contains the active final
    context. Assistant spans from the other Samples are projected onto that
    context only when their token ids match exactly. Unmatched retokenized
    boundaries remain masked instead of receiving invalid rollout log-probs.
    """
    if not samples:
        raise ValueError("cannot merge an empty trajectory")

    # A later sample wins ties because it is more likely to be the active leaf.
    anchor_index, anchor = max(
        enumerate(samples), key=lambda item: (len(item[1].tokens or []), item[0])
    )
    anchor_tokens = list(anchor.tokens or [])
    if not anchor_tokens:
        raise ValueError("trajectory anchor has no tokens")

    first = samples[0]
    first_response_length = min(int(first.response_length or 0), len(first.tokens or []))
    first_prompt_length = len(first.tokens or []) - first_response_length
    common_prompt_length = _common_prefix_length(list(first.tokens or []), anchor_tokens)
    prompt_length = min(first_prompt_length, common_prompt_length, len(anchor_tokens))
    response_length = len(anchor_tokens) - prompt_length
    merged_mask = [0] * response_length
    merged_log_probs = [0.0] * response_length

    matched_tokens = 0
    unmatched_tokens = 0
    search_from = prompt_length
    for sample_index, sample in enumerate(samples):
        sample_tokens = list(sample.tokens or [])
        direct_prefix = anchor_tokens[: len(sample_tokens)] == sample_tokens
        for absolute_start, trained_tokens, log_probs in _trained_spans(sample):
            if direct_prefix:
                target_start = absolute_start
            elif sample_index == anchor_index:
                target_start = absolute_start
            else:
                target_start = _find_subsequence(anchor_tokens, trained_tokens, search_from)

            target_end = target_start + len(trained_tokens)
            if (
                target_start < prompt_length
                or target_start < 0
                or target_end > len(anchor_tokens)
                or anchor_tokens[target_start:target_end] != trained_tokens
            ):
                unmatched_tokens += len(trained_tokens)
                continue

            relative_start = target_start - prompt_length
            relative_end = target_end - prompt_length
            merged_mask[relative_start:relative_end] = [1] * len(trained_tokens)
            merged_log_probs[relative_start:relative_end] = log_probs
            matched_tokens += len(trained_tokens)
            search_from = max(search_from, target_end)

    if not any(merged_mask):
        raise ValueError("trajectory merge produced no trainable assistant tokens")

    merged = copy.copy(anchor)
    merged.tokens = anchor_tokens
    merged.response_length = response_length
    merged.loss_mask = merged_mask
    merged.rollout_log_probs = merged_log_probs
    merged.remove_sample = False
    merged.reward = next((sample.reward for sample in reversed(samples) if sample.reward is not None), None)
    merged.non_generation_time = sum(float(getattr(sample, "non_generation_time", 0.0) or 0.0) for sample in samples)

    metadata = dict(getattr(anchor, "metadata", None) or {})
    metadata["trajectory_merge"] = {
        "source_samples": len(samples),
        "anchor_index": anchor_index,
        "matched_train_tokens": matched_tokens,
        "unmatched_train_tokens": unmatched_tokens,
        "final_tokens": len(anchor_tokens),
    }
    merged.metadata = metadata
    return merged

