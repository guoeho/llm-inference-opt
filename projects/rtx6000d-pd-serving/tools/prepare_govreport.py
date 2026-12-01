#!/usr/bin/env python3
"""Prepare exact-length GovReport prompts with the DSV4 tokenizer."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import tempfile

SOURCE_FILES = ('train-00000-of-00002.parquet', 'train-00001-of-00002.parquet')
INSTRUCTION = (
    'Read the government report below and write a detailed summary in English. '
    'Cover its background, central questions, major findings, supporting evidence, '
    'and conclusions or recommendations where present. Preserve important facts '
    'and figures, organize the summary into coherent paragraphs, and do not add '
    'information that is absent from the report.'
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def filename(isl, count):
    return f'govreport-isl{isl}-exact-n{count}.jsonl'


class Context:
    def __init__(self, args):
        import pyarrow.parquet as pq
        from transformers import AutoTokenizer

        model = args.model_dir.resolve()
        spec = importlib.util.spec_from_file_location(
            'govreport_dsv4_encoding', model / 'encoding/encoding_dsv4.py')
        self.encoder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.encoder)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, trust_remote_code=True, local_files_only=True)
        require(self.tokenizer.is_fast, 'A fast tokenizer with character offsets is required')
        self.docs = {
            name: pq.read_table(args.source_dir / name, columns=['report'],
                                use_threads=False)['report'].to_pylist()
            for name in SOURCE_FILES
        }
        self.overhead = self.length(self.prompt(''))

    def prompt(self, report):
        content = INSTRUCTION + '\n\nReport:\n' + report + '\n\nDetailed summary:\n'
        return self.encoder.encode_messages(
            [{'role': 'user', 'content': content}], thinking_mode='chat')

    def length(self, prompt):
        return len(self.tokenizer(prompt).input_ids)

    def exact_prefix(self, doc, isl):
        offsets = self.tokenizer(
            doc, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
        if not offsets:
            return None
        index, seen, cut = min(isl - self.overhead, len(offsets) - 1), set(), 0
        for _ in range(8):
            if index in seen or not 0 <= index < len(offsets):
                break
            seen.add(index)
            cut = offsets[index][0]
            prompt = self.prompt(doc[:cut])
            length = self.length(prompt)
            if cut > 0 and length == isl:
                return prompt
            index += isl - length
        for distance in range(1, 17):
            for candidate in (cut - distance, cut + distance):
                if 0 < candidate <= len(doc):
                    prompt = self.prompt(doc[:candidate])
                    if self.length(prompt) == isl:
                        return prompt
        return None


def generate(ctx, args):
    require(args.isl > ctx.overhead, f'ISL must exceed prompt overhead {ctx.overhead}')
    candidates, seen_reports = [], set()
    for name, docs in ctx.docs.items():
        for index, doc in enumerate(docs):
            if not isinstance(doc, str) or not doc.strip() or doc in seen_reports:
                continue
            seen_reports.add(doc)
            candidates.append((name, index))
    require(len(candidates) >= args.count, 'Not enough unique source reports')
    random.Random(args.seed).shuffle(candidates)

    rows, seen_prompts = [], set()
    for name, index in candidates:
        doc = ctx.docs[name][index]
        if ctx.length(ctx.prompt(doc)) < args.isl:
            continue
        prompt = ctx.exact_prefix(doc, args.isl)
        if prompt is None or prompt in seen_prompts:
            continue
        seen_prompts.add(prompt)
        rows.append({
            'id': f'govreport-isl{args.isl}-{name.split("-of-")[0]}-row{index}',
            'prompt': prompt,
            'input_tokens': args.isl,
        })
        if len(rows) % 128 == 0:
            print(f'Selected {len(rows)}/{args.count} prompts', flush=True)
        if len(rows) == args.count:
            break
    require(len(rows) == args.count,
            f'Not enough exact-length prompts: requested {args.count}, found {len(rows)}; no output written')
    return rows


def publish(args, rows):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dest = args.output_dir / filename(args.isl, args.count)
    # Publish a complete file without overwriting any existing dataset.
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=args.output_dir) as tmp:
        path = Path(tmp) / dest.name
        with path.open('x', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
        os.link(path, dest)
    print(f'Wrote {dest}: {len(rows)} prompts, {args.isl} input tokens each')


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, required=True,
                        help='Local document/ directory containing both GovReport train Parquets')
    parser.add_argument('--model-dir', type=Path, required=True,
                        help='Local DeepSeek-V4-Flash-0731-NVFP4 tokenizer/encoding directory')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--isl', type=positive, required=True)
    parser.add_argument('--count', type=positive, required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    try:
        dest = args.output_dir / filename(args.isl, args.count)
        require(not dest.exists(), f'Refusing to overwrite {dest}')
        rows = generate(Context(args), args)
        publish(args, rows)
    except (ValueError, OSError, ImportError, KeyError, TypeError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
