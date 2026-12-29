#!/usr/bin/env python3
"""Download and export YOLOv11 pallet models to PT, ONNX, and TensorRT FP16."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Optional, Tuple
import urllib.request


DEFAULT_VARIANTS: Tuple[Tuple[str, int], ...] = (
    ('n', 320),
    ('n', 640),
    ('n', 960),
    ('n', 1280),
    ('s', 640),
    ('s', 1280),
)

DEFAULT_HF_ORG = 'EFFGRP'


@dataclass
class ExportRecord:
    """Result record for one model/resolution/format export attempt."""

    variant: str
    resolution: int
    fmt: str
    status: str
    output_path: str
    note: str = ''


def parse_variants(raw_variants: Optional[List[str]]) -> List[Tuple[str, int]]:
    """Parse CLI variant specs like 'n:320,640,960,1280' into (size, res) pairs."""
    if not raw_variants:
        return list(DEFAULT_VARIANTS)

    parsed: List[Tuple[str, int]] = []
    for spec in raw_variants:
        if ':' not in spec:
            raise ValueError(
                f"Invalid variant spec '{spec}'. Expected format '<size>:<r1>,<r2>'."
            )
        size, res_list = spec.split(':', 1)
        size = size.strip().lower()
        for res_token in res_list.split(','):
            res_token = res_token.strip()
            if res_token:
                parsed.append((size, int(res_token)))
    return parsed


def check_backend_available(fmt: str) -> Tuple[bool, str]:
    """Check whether Python dependencies for the requested export format exist."""
    if fmt == 'pt':
        return True, ''
    if fmt == 'onnx':
        try:
            import onnx  # noqa: F401
            return True, ''
        except ImportError:
            return False, 'onnx package not installed (pip install onnx onnxruntime-gpu)'
    if fmt == 'engine':
        try:
            import tensorrt  # noqa: F401
            import torch
            if not torch.cuda.is_available():
                return False, 'CUDA GPU is required for TensorRT .engine export'
            return True, ''
        except ImportError:
            return False, 'tensorrt package not installed'
    return False, f'Unsupported format: {fmt}'


def try_download_from_hf(
    hf_org: str,
    size: str,
    resolution: int,
    dest_pt: Path,
    dry_run: bool = False,
) -> Tuple[bool, str]:
    """Attempt to download a .pt checkpoint from Hugging Face Hub."""
    repo_id = f'{hf_org}/yolov11{size}-warehouse-pallets-{resolution}'
    candidate_files = [
        f'whole_pallet_{size}_{resolution}.pt',
        f'yolov11{size}_pallet_{resolution}.pt',
        'best.pt',
        'model.pt',
    ]
    if dry_run:
        return True, f'dry-run download from {repo_id} -> {dest_pt.name}'

    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub import list_repo_files
        use_hf_lib = True
    except ImportError:
        use_hf_lib = False

    if use_hf_lib:
        try:
            repo_files = list_repo_files(repo_id=repo_id)
        except Exception as exc:
            return False, f'HF repo {repo_id} unavailable: {exc}'
    else:
        api_url = f'https://huggingface.co/api/models/{repo_id}'
        try:
            with urllib.request.urlopen(api_url, timeout=30) as resp:
                meta = json.loads(resp.read().decode('utf-8'))
            repo_files = [s.get('rfilename', '') for s in meta.get('siblings', [])]
        except Exception as exc:
            return False, f'HF API {repo_id} unavailable: {exc}'

    selected = None
    for candidate in candidate_files:
        if candidate in repo_files:
            selected = candidate
            break
    if selected is None:
        pt_files = [f for f in repo_files if f.endswith('.pt')]
        if pt_files:
            selected = pt_files[0]

    if selected is None:
        return False, f'No .pt file found in HF repo {repo_id}'

    dest_pt.parent.mkdir(parents=True, exist_ok=True)
    if use_hf_lib:
        downloaded = hf_hub_download(repo_id=repo_id, filename=selected)
        shutil.copy2(downloaded, dest_pt)
    else:
        file_url = f'https://huggingface.co/{repo_id}/resolve/main/{selected}'
        tmp_dest = dest_pt.with_suffix('.pt.part')
        try:
            with urllib.request.urlopen(file_url, timeout=60) as resp:
                with tmp_dest.open('wb') as out_f:
                    shutil.copyfileobj(resp, out_f)
            tmp_dest.replace(dest_pt)
        except Exception as exc:
            if tmp_dest.exists():
                tmp_dest.unlink()
            return False, f'Download failed from {file_url}: {exc}'

    return True, f'downloaded {repo_id}/{selected}'


def resolve_source_pt(
    models_dir: Path,
    size: str,
    resolution: int,
    base_pt_map: Dict[str, Optional[Path]],
    allow_download: bool,
    hf_org: str,
    dry_run: bool,
) -> Tuple[Optional[Path], str]:
    """Locate or download the .pt checkpoint used to export a variant."""
    exact_pt = models_dir / f'whole_pallet_{size}_{resolution}.pt'
    if exact_pt.is_file():
        return exact_pt, 'existing exact .pt'

    if allow_download:
        ok, msg = try_download_from_hf(
            hf_org=hf_org,
            size=size,
            resolution=resolution,
            dest_pt=exact_pt,
            dry_run=dry_run,
        )
        if ok:
            return exact_pt, msg

    # Fall back to a base checkpoint for the same model scale (e.g., n_640 -> n_320 ONNX)
    base_pt = base_pt_map.get(size)
    if base_pt is not None and base_pt.is_file():
        return base_pt, f'fallback base checkpoint ({base_pt.name})'

    # Auto-discover any local whole_pallet_{size}_*.pt
    local_matches = sorted(models_dir.glob(f'whole_pallet_{size}_*.pt'))
    if local_matches:
        return local_matches[0], f'auto-discovered base ({local_matches[0].name})'

    return None, f'no local .pt for yolov11{size} @ {resolution}'


def export_single(
    source_pt: Path,
    target_path: Path,
    fmt: str,
    resolution: int,
    device: str,
    half: bool,
    opset: int,
    simplify: bool,
    workspace_gb: int,
    overwrite: bool,
    dry_run: bool,
) -> Tuple[str, str]:
    """Export one source .pt checkpoint to .onnx or .engine at target_path."""
    if target_path.is_file() and not overwrite:
        return 'skipped', 'already exists (use --overwrite to regenerate)'

    if dry_run:
        return (
            'dry-run',
            f'would export {source_pt.name} -> {target_path.name} (imgsz={resolution})',
        )

    from ultralytics import YOLO

    # Export from a temporary copy when target stem differs from source stem
    # so Ultralytics never overwrites an existing sibling artifact.
    temp_dir: Optional[Path] = None
    export_src = source_pt
    if source_pt.stem != target_path.stem:
        temp_dir = target_path.parent / f'.export_tmp_{target_path.stem}'
        temp_dir.mkdir(parents=True, exist_ok=True)
        export_src = temp_dir / f'{target_path.stem}.pt'
        shutil.copy2(source_pt, export_src)

    try:
        model = YOLO(str(export_src))
        if fmt == 'onnx':
            exported = Path(
                model.export(
                    format='onnx',
                    imgsz=resolution,
                    opset=opset,
                    simplify=simplify,
                    dynamic=False,
                )
            )
        elif fmt == 'engine':
            use_half = half
            if use_half:
                import tensorrt as trt
                if not hasattr(trt.BuilderFlag, 'FP16'):
                    use_half = False
            export_kwargs = {
                'format': 'engine',
                'imgsz': resolution,
                'half': use_half,
                'workspace': workspace_gb,
            }
            if device:
                export_kwargs['device'] = device
            exported = Path(model.export(**export_kwargs))
        else:
            return 'failed', f'Unsupported export format: {fmt}'

        target_path.parent.mkdir(parents=True, exist_ok=True)
        if exported.resolve() != target_path.resolve():
            shutil.move(str(exported), str(target_path))
        return 'ok', f'exported from {source_pt.name}'
    except Exception as exc:
        return 'failed', str(exc)
    finally:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def print_summary(records: List[ExportRecord]) -> None:
    """Print a clean Markdown table summarizing all export actions."""
    print('\n| Model | Resolution | Format | Status | Output | Notes |')
    print('| :--- | :---: | :---: | :---: | :--- | :--- |')
    for rec in records:
        print(
            f'| yolov11{rec.variant} | {rec.resolution} | {rec.fmt} | '
            f'{rec.status} | `{rec.output_path}` | {rec.note} |'
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for model export."""
    default_models_dir = Path(__file__).resolve().parent.parent / 'models'
    parser = argparse.ArgumentParser(
        description=(
            'Download/export YOLOv11 warehouse pallet models across '
            '.pt, .onnx, and TensorRT FP16 (.engine).'
        )
    )
    parser.add_argument(
        '--models-dir',
        type=Path,
        default=default_models_dir,
        help='Directory containing input .pt weights and exported artifacts.',
    )
    parser.add_argument(
        '--variants',
        nargs='+',
        default=None,
        help=(
            'Model scale and resolution specs, e.g. '
            'n:320,640,960,1280 s:640,1280'
        ),
    )
    parser.add_argument(
        '--formats',
        nargs='+',
        choices=['pt', 'onnx', 'engine'],
        default=['pt', 'onnx', 'engine'],
        help='Target formats to prepare/export.',
    )
    parser.add_argument(
        '--download',
        action='store_true',
        help='Attempt to download missing .pt weights from Hugging Face Hub.',
    )
    parser.add_argument(
        '--hf-org',
        type=str,
        default=DEFAULT_HF_ORG,
        help='Hugging Face organization/user prefix for model repos.',
    )
    parser.add_argument(
        '--base-n-pt',
        type=Path,
        default=None,
        help='Optional fallback .pt checkpoint for yolov11n multi-res export.',
    )
    parser.add_argument(
        '--base-s-pt',
        type=Path,
        default=None,
        help='Optional fallback .pt checkpoint for yolov11s multi-res export.',
    )
    parser.add_argument(
        '--device',
        type=str,
        default='0',
        help='CUDA device index for TensorRT export (default: 0).',
    )
    parser.add_argument(
        '--no-half',
        action='store_true',
        help='Disable FP16 for TensorRT export (defaults to FP16).',
    )
    parser.add_argument(
        '--opset',
        type=int,
        default=17,
        help='ONNX opset version (default: 17).',
    )
    parser.add_argument(
        '--no-simplify',
        action='store_true',
        help='Disable onnxsim graph simplification during ONNX export.',
    )
    parser.add_argument(
        '--workspace-gb',
        type=int,
        default=4,
        help='TensorRT workspace memory budget in GiB (default: 4).',
    )
    parser.add_argument(
        '--overwrite',
        action='store_true',
        help='Regenerate artifacts even if target files already exist.',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print planned actions without downloading or exporting.',
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the multi-resolution, multi-backend model export pipeline."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    variants = parse_variants(args.variants)
    models_dir: Path = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    base_pt_map: Dict[str, Optional[Path]] = {
        'n': args.base_n_pt.resolve() if args.base_n_pt else None,
        's': args.base_s_pt.resolve() if args.base_s_pt else None,
    }

    records: List[ExportRecord] = []
    backend_availability = {
        fmt: check_backend_available(fmt) for fmt in args.formats
    }

    for size, res in variants:
        source_pt, source_note = resolve_source_pt(
            models_dir=models_dir,
            size=size,
            resolution=res,
            base_pt_map=base_pt_map,
            allow_download=args.download,
            hf_org=args.hf_org,
            dry_run=args.dry_run,
        )

        for fmt in args.formats:
            target_path = models_dir / f'whole_pallet_{size}_{res}.{fmt}'

            if fmt == 'pt':
                if target_path.is_file():
                    records.append(
                        ExportRecord(size, res, fmt, 'ok', target_path.name, 'present locally')
                    )
                elif source_pt is not None and source_pt.resolve() == target_path.resolve():
                    records.append(
                        ExportRecord(size, res, fmt, 'dry-run', target_path.name, source_note)
                    )
                elif source_pt is not None:
                    records.append(
                        ExportRecord(
                            size, res, fmt, 'skipped', target_path.name,
                            f'using {source_pt.name} for exports; run --download for native .pt',
                        )
                    )
                else:
                    records.append(
                        ExportRecord(size, res, fmt, 'missing', target_path.name, source_note)
                    )
                continue

            available, reason = backend_availability[fmt]
            if not available and not args.dry_run:
                records.append(
                    ExportRecord(size, res, fmt, 'skipped', target_path.name, reason)
                )
                continue

            if source_pt is None:
                records.append(
                    ExportRecord(size, res, fmt, 'missing', target_path.name, source_note)
                )
                continue

            status, note = export_single(
                source_pt=source_pt,
                target_path=target_path,
                fmt=fmt,
                resolution=res,
                device=args.device,
                half=not args.no_half,
                opset=args.opset,
                simplify=not args.no_simplify,
                workspace_gb=args.workspace_gb,
                overwrite=args.overwrite,
                dry_run=args.dry_run,
            )
            records.append(
                ExportRecord(size, res, fmt, status, target_path.name, note)
            )

    print_summary(records)
    has_failure = any(rec.status == 'failed' for rec in records)
    return 1 if has_failure else 0


if __name__ == '__main__':
    sys.exit(main())
