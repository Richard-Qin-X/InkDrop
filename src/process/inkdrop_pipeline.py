from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import cv2
import h5py
import numpy as np
import pandas as pd


IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
VIDEO_EXTS = {'.mp4', '.mov', '.mkv', '.avi', '.webm'}


@dataclass(frozen=True)
class SourceItem:
    source_path: Path
    source_video_id: str
    source_type: str
    source_kind: str
    frame_files: list[Path] | None = None
    trim_start_sec: float = 0.0
    trim_end_sec: float | None = None
    direction_fix: str = 'none'
    notes: str = ''


def _natural_key(text: str) -> list[object]:
    parts = re.split(r'(\d+)', text)
    key: list[object] = []
    for part in parts:
        if part.isdigit():
            key.append(int(part))
        else:
            key.append(part.lower())
    return key


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _string_dtype():
    return h5py.string_dtype(encoding='utf-8')


def _as_float(value, default=0.0) -> float:
    if value in (None, '', 'none'):
        return float(default)
    return float(value)


def _as_optional_float(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return float(value)


def _parse_youtube_id(path: Path) -> str:
    match = re.search(r'\[([A-Za-z0-9_-]{6,})\]', path.name)
    if match:
        return match.group(1)
    return path.stem


def _parse_frame_prefix(path: Path) -> str | None:
    match = re.match(r'(.+)_frame_\d+$', path.stem)
    if match:
        return match.group(1)
    return None


def discover_sources(data_roots: Sequence[str | os.PathLike[str]]) -> list[SourceItem]:
    """Discover Kaggle frame groups and YouTube videos under the given roots."""

    frame_groups: dict[tuple[Path, str], list[Path]] = {}
    video_files: list[Path] = []

    for root in data_roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for path in root_path.rglob('*'):
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in VIDEO_EXTS:
                video_files.append(path)
            elif suffix in IMAGE_EXTS:
                prefix = _parse_frame_prefix(path)
                if prefix is None:
                    prefix = path.parent.name or path.stem
                key = (path.parent, prefix)
                frame_groups.setdefault(key, []).append(path)

    items: list[SourceItem] = []
    for (parent_dir, prefix), files in sorted(frame_groups.items(), key=lambda item: (str(item[0][0]), item[0][1])):
        files = sorted(files, key=lambda p: _natural_key(p.name))
        items.append(
            SourceItem(
                source_path=parent_dir,
                source_video_id=prefix,
                source_type='kaggle',
                source_kind='frames',
                frame_files=files,
                notes='auto-discovered frame group',
            )
        )

    for video in sorted(video_files, key=lambda p: _natural_key(p.name)):
        items.append(
            SourceItem(
                source_path=video,
                source_video_id=_parse_youtube_id(video),
                source_type='youtube',
                source_kind='video',
                notes='auto-discovered video file',
            )
        )

    return items


def _ffmpeg_bin() -> str:
    candidates = [
        os.environ.get('FFMPEG_BIN'),
        '/home/group6/miniconda3/envs/OpenSTL/bin/ffmpeg',
        'ffmpeg',
    ]
    for candidate in candidates:
        if not candidate:
            continue
        if shutil.which(candidate) or Path(candidate).exists():
            return candidate
    return 'ffmpeg'


def _ffprobe_bin() -> str:
    candidates = [
        os.environ.get('FFPROBE_BIN'),
        '/home/group6/miniconda3/envs/OpenSTL/bin/ffprobe',
        'ffprobe',
    ]
    for candidate in candidates:
        if not candidate:
            continue
        if shutil.which(candidate) or Path(candidate).exists():
            return candidate
    return 'ffprobe'


def _ffmpeg_has_nvenc(ffmpeg_bin: str) -> bool:
    try:
        result = subprocess.run(
            [ffmpeg_bin, '-hide_banner', '-encoders'],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return False
    return 'h264_nvenc' in result.stdout


def _direction_filters(direction_fix: str) -> list[str]:
    direction_fix = (direction_fix or 'none').lower()
    if direction_fix in ('none', 'identity', ''):
        return []
    if direction_fix in ('vflip', 'flip_vertical', 'vertical_flip'):
        return ['vflip']
    if direction_fix in ('hflip', 'flip_horizontal', 'horizontal_flip'):
        return ['hflip']
    if direction_fix in ('transpose_cw', 'rotate_left_to_top', 'left_to_top'):
        return ['transpose=1']
    if direction_fix in ('transpose_ccw', 'rotate_right_to_top', 'right_to_top'):
        return ['transpose=2']
    raise ValueError(f'Unsupported direction_fix: {direction_fix}')


def normalize_video_with_ffmpeg(
    source_path: Path,
    output_path: Path,
    fps: int = 25,
    trim_start_sec: float = 0.0,
    trim_end_sec: float | None = None,
    direction_fix: str = 'none',
    use_gpu: bool = True,
) -> Path:
    """Normalize a video with ffmpeg, optionally using NVENC."""

    ffmpeg_bin = _ffmpeg_bin()
    _ensure_dir(output_path.parent)

    filters = [f'fps={fps}']
    filters.extend(_direction_filters(direction_fix))
    vf = ','.join(filters)

    cmd = [ffmpeg_bin, '-y']
    if trim_start_sec and trim_start_sec > 0:
        cmd.extend(['-ss', f'{trim_start_sec:.6f}'])
    cmd.extend(['-i', str(source_path)])
    if trim_end_sec is not None and trim_end_sec > trim_start_sec:
        cmd.extend(['-t', f'{trim_end_sec - trim_start_sec:.6f}'])
    cmd.extend(['-vf', vf])
    if use_gpu and _ffmpeg_has_nvenc(ffmpeg_bin):
        cmd.extend(['-c:v', 'h264_nvenc', '-preset', 'p5', '-cq', '19'])
    else:
        cmd.extend(['-c:v', 'libx264', '-crf', '18', '-preset', 'medium'])
    cmd.extend(['-pix_fmt', 'yuv420p', '-an', str(output_path)])

    subprocess.run(cmd, check=True)
    return output_path


def _read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f'Failed to read image: {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _center_crop_resize(image: np.ndarray, size: int = 256) -> np.ndarray:
    height, width = image.shape[:2]
    crop_size = min(height, width)
    top = max(0, (height - crop_size) // 2)
    left = max(0, (width - crop_size) // 2)
    cropped = image[top:top + crop_size, left:left + crop_size]
    resized = cv2.resize(cropped, (size, size), interpolation=cv2.INTER_AREA)
    return resized


def _probe_frame_count_video(path: Path) -> tuple[int, float]:
    ffprobe_bin = _ffprobe_bin()
    cmd = [
        ffprobe_bin,
        '-v', 'error',
        '-select_streams', 'v:0',
        '-show_entries', 'stream=nb_frames,avg_frame_rate,r_frame_rate',
        '-show_entries', 'format=duration',
        '-of', 'json',
        str(path),
    ]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    info = json.loads(result.stdout)
    stream = info['streams'][0]

    duration_str = info.get('format', {}).get('duration', 0.0)
    try:
        duration = float(duration_str)
    except (ValueError, TypeError):
        duration = 0.0

    nb_frames = stream.get('nb_frames')
    if nb_frames and str(nb_frames).isdigit():
        return int(nb_frames), duration
    fps_text = stream.get('avg_frame_rate') or stream.get('r_frame_rate') or '25/1'
    num, den = fps_text.split('/')
    fps = float(num) / float(den)
    return int(round(duration * fps)), duration


def _probe_frame_count_images(frame_files: Sequence[Path]) -> tuple[int, float]:
    return len(frame_files), float(len(frame_files)) / 25.0


def _load_raw_frames(item: SourceItem, cache_dir: Path | None, fps: int, use_gpu: bool, size: int) -> tuple[list[np.ndarray], float]:
    if item.source_kind == 'frames':
        if not item.frame_files:
            raise ValueError(f'No frame files for {item.source_video_id}')
        frames = []
        for path in item.frame_files:
            img = _read_image(path)
            frames.append(_center_crop_resize(img, size=size))
        return frames, len(frames) / float(fps)

    if item.source_kind != 'video':
        raise ValueError(f'Unsupported source_kind: {item.source_kind}')

    normalized_path = None
    if cache_dir is not None:
        _ensure_dir(cache_dir)
        signature = f'{item.source_path.resolve()}|{fps}|{item.trim_start_sec}|{item.trim_end_sec}|{item.direction_fix}'
        digest = hashlib.sha1(signature.encode('utf-8')).hexdigest()[:16]
        normalized_path = cache_dir / f'{item.source_video_id}_{digest}.mp4'
    else:
        tmp_dir = tempfile.TemporaryDirectory()
        normalized_path = Path(tmp_dir.name) / f'{item.source_video_id}.mp4'

    if not normalized_path.exists():
        normalize_video_with_ffmpeg(
            source_path=item.source_path,
            output_path=normalized_path,
            fps=fps,
            trim_start_sec=item.trim_start_sec,
            trim_end_sec=item.trim_end_sec,
            direction_fix=item.direction_fix,
            use_gpu=use_gpu,
        )

    capture = cv2.VideoCapture(str(normalized_path))
    if not capture.isOpened():
        raise RuntimeError(f'Failed to open normalized video: {normalized_path}')
    
    frames: list[np.ndarray] = []
    while True:
        success, frame = capture.read()
        if not success:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(_center_crop_resize(frame_rgb, size=size)) # 边读边裁，防止内存爆炸
    capture.release()

    if cache_dir is None and normalized_path.exists():
        try:
            normalized_path.unlink()
        except OSError:
            pass 

    return frames, len(frames) / float(fps)

def _segment_frames(
    frames: Sequence[np.ndarray],
    fps: int,
    clip_seconds: int = 20,
    overlap_seconds: int = 10,
    short_min_seconds: int = 12,
) -> list[tuple[list[np.ndarray], int, int]]:
    total_frames = len(frames)
    clip_frames = clip_seconds * fps
    short_frames = short_min_seconds * fps
    stride_frames = max(1, (clip_seconds - overlap_seconds) * fps)

    if total_frames < short_frames:
        return [(list(frames), 0, total_frames)]

    if total_frames < clip_frames:
        return [(list(frames), 0, total_frames)]

    segments: list[tuple[list[np.ndarray], int, int]] = []
    for start in range(0, total_frames - clip_frames + 1, stride_frames):
        end = start + clip_frames
        segments.append((list(frames[start:end]), start, end))

    if not segments:
        segments.append((list(frames), 0, total_frames))
    return segments


def _clip_id(source_type: str, source_video_id: str, clip_index: int, start_frame: int, end_frame: int) -> str:
    return f'{source_type}_{source_video_id}_c{clip_index:02d}_t{start_frame:05d}-{end_frame:05d}'


def _split_source_ids(source_ids: Sequence[str], seed: int = 42) -> dict[str, str]:
    ids = list(source_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    if n == 0:
        return {}
    train_end = max(1, int(round(n * 0.7)))
    val_end = max(train_end + 1 if n >= 3 else train_end, int(round(n * 0.85)))
    val_end = min(val_end, n)
    split_map: dict[str, str] = {}
    for idx, source_id in enumerate(ids):
        if idx < train_end:
            split_map[source_id] = 'train'
        elif idx < val_end:
            split_map[source_id] = 'val'
        else:
            split_map[source_id] = 'test'
    return split_map


def _write_split_json(split_dir: Path, metadata: pd.DataFrame) -> None:
    _ensure_dir(split_dir)
    for split_name in ['train', 'val', 'test', 'short_only']:
        clip_ids = metadata.loc[metadata['split'] == split_name, 'clip_id'].tolist()
        with (split_dir / f'{split_name}.json').open('w', encoding='utf-8') as handle:
            json.dump(clip_ids, handle, ensure_ascii=False, indent=2)


def _write_window_index(index_dir: Path, metadata: pd.DataFrame, pre_seq_length: int, aft_seq_length: int, stride: int) -> None:
    _ensure_dir(index_dir)
    total_length = pre_seq_length + aft_seq_length
    dtype = np.dtype([('clip_id', 'U256'), ('start_idx', np.int32), ('end_idx', np.int32)])
    for split_name in ['train', 'val', 'test']:
        rows: list[tuple[str, int, int]] = []
        split_rows = metadata.loc[metadata['split'] == split_name]
        for _, row in split_rows.iterrows():
            frame_count = int(row['frame_count'])
            if frame_count < total_length:
                continue
            for start in range(0, frame_count - total_length + 1, stride):
                rows.append((row['clip_id'], start, start + total_length))
        np.save(index_dir / f'{split_name}_windows.npy', np.asarray(rows, dtype=dtype))


def build_sequences(
    data_roots: Sequence[str | os.PathLike[str]],
    output_root: str | os.PathLike[str],
    fps: int = 25,
    size: int = 256,
    clip_seconds: int = 20,
    overlap_seconds: int = 10,
    short_min_seconds: int = 12,
    seed: int = 42,
    use_gpu: bool = True,
    transform_version: str = 'v1',
    cache_dir: str | os.PathLike[str] | None = None,
    trim_manifest: str | os.PathLike[str] | None = None,
) -> pd.DataFrame:
    """Build the RGB canonical clip library and metadata."""

    output_root = Path(output_root)
    processed_dir = output_root / 'processed'
    split_dir = output_root / 'splits'
    index_dir = output_root / 'indices'
    _ensure_dir(processed_dir)
    _ensure_dir(split_dir)
    _ensure_dir(index_dir)

    items = discover_sources(data_roots)
    if trim_manifest is not None:
        trim_df = pd.read_csv(trim_manifest)
        trim_df['source_video_id'] = trim_df['source_video_id'].astype(str)
        trim_map = trim_df.set_index('source_video_id').to_dict(orient='index')
        updated_items: list[SourceItem] = []
        for item in items:
            info = trim_map.get(item.source_video_id, {})
            updated_items.append(
                SourceItem(
                    source_path=item.source_path,
                    source_video_id=item.source_video_id,
                    source_type=item.source_type,
                    source_kind=item.source_kind,
                    frame_files=item.frame_files,
                    trim_start_sec=_as_float(info.get('trim_start_sec', item.trim_start_sec), item.trim_start_sec),
                    trim_end_sec=_as_optional_float(info.get('trim_end_sec', item.trim_end_sec)),
                    direction_fix=str(info.get('direction_fix', item.direction_fix) or item.direction_fix),
                    notes=str(info.get('notes', item.notes) or item.notes),
                )
            )
        items = updated_items

    source_summary: list[dict[str, object]] = []
    for item in items:
        if item.source_kind == 'frames':
            frame_count, duration = _probe_frame_count_images(item.frame_files or [])
        else:
            frame_count, duration = _probe_frame_count_video(item.source_path)
            if item.trim_start_sec:
                duration = max(0.0, duration - item.trim_start_sec)
            if item.trim_end_sec is not None:
                duration = max(0.0, item.trim_end_sec - item.trim_start_sec)
        source_summary.append(
            {
            'source_key': f'{item.source_type}:{item.source_video_id}',
                'source_video_id': item.source_video_id,
                'frame_count': int(frame_count),
                'duration_sec': float(duration),
                'source_type': item.source_type,
                'source_kind': item.source_kind,
            }
        )

    source_df = pd.DataFrame(source_summary).drop_duplicates('source_key', keep='first')
    eligible_source_keys = source_df.loc[source_df['duration_sec'] >= short_min_seconds, 'source_key'].tolist()
    split_map = _split_source_ids(eligible_source_keys, seed=seed)

    records: list[dict[str, object]] = []
    rgb_h5_path = processed_dir / 'inkdrop_256.h5'
    if rgb_h5_path.exists():
        rgb_h5_path.unlink()

    with tempfile.TemporaryDirectory(prefix='inkdrop_rgb_cache_') as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        with h5py.File(rgb_h5_path, 'w') as rgb_h5:
            clips_group = rgb_h5.create_group('clips')
            for item in items:
                raw_frames, duration = _load_raw_frames(item, Path(cache_dir) if cache_dir else tmp_dir, fps=fps, use_gpu=use_gpu, size=size)
                
                processed_frames = raw_frames 
                
                segments = _segment_frames(
                    processed_frames,
                    fps=fps,
                    clip_seconds=clip_seconds,
                    overlap_seconds=overlap_seconds,
                    short_min_seconds=short_min_seconds,
                )
                source_key = f'{item.source_type}:{item.source_video_id}'
                
                if source_key in split_map:
                    source_split = split_map[source_key]
                else:
                    source_split = 'short_only'

                for clip_index, (segment_frames, start_frame, end_frame) in enumerate(segments):
                    clip_frames = np.stack(segment_frames, axis=0).astype(np.uint8)
                    clip_name = _clip_id(item.source_type, item.source_video_id, clip_index, start_frame, end_frame)
                    clip_group = clips_group.create_group(clip_name)
                    clip_group.create_dataset('frames', data=clip_frames, compression='gzip', compression_opts=4, shuffle=True)
                    clip_group.attrs['clip_id'] = clip_name
                    clip_group.attrs['source_video_id'] = item.source_video_id
                    clip_group.attrs['source_type'] = item.source_type
                    clip_group.attrs['source_kind'] = item.source_kind
                    clip_group.attrs['fps'] = fps
                    clip_group.attrs['frame_count'] = int(clip_frames.shape[0])
                    clip_group.attrs['duration_sec'] = float(clip_frames.shape[0] / fps)
                    clip_group.attrs['width'] = size
                    clip_group.attrs['height'] = size
                    clip_group.attrs['split'] = source_split
                    clip_group.attrs['transform_version'] = transform_version
                    clip_group.attrs['direction_fix'] = item.direction_fix
                    clip_group.attrs['trim_start_sec'] = float(item.trim_start_sec)
                    clip_group.attrs['trim_end_sec'] = float(item.trim_end_sec) if item.trim_end_sec is not None else -1.0
                    clip_group.attrs['mask_quality'] = 'unknown'
                    clip_group.attrs['notes'] = item.notes

                    records.append(
                        {
                            'clip_id': clip_name,
                            'source_video_id': item.source_video_id,
                            'source_name': item.source_path.name,
                            'source_type': item.source_type,
                            'fps': fps,
                            'frame_count': int(clip_frames.shape[0]),
                            'duration_sec': float(clip_frames.shape[0] / fps),
                            'width': size,
                            'height': size,
                            'split': source_split,
                            'transform_version': transform_version,
                            'direction_fix': item.direction_fix,
                            'trim_start_sec': float(item.trim_start_sec),
                            'trim_end_sec': float(item.trim_end_sec) if item.trim_end_sec is not None else np.nan,
                            'mask_quality': 'unknown',
                            'mask_method': '',
                            'mask_version': '',
                            'split_version': f'seed_{seed}',
                            'index_version': 'v1',
                            'notes': item.notes,
                        }
                    )

    metadata = pd.DataFrame(records)
    if not metadata.empty:
        metadata = metadata.sort_values(['split', 'source_video_id', 'clip_id']).reset_index(drop=True)
    metadata_path = processed_dir / 'metadata.csv'
    metadata.to_csv(metadata_path, index=False)

    _write_split_json(split_dir, metadata)
    _write_window_index(index_dir, metadata, pre_seq_length=10, aft_seq_length=10, stride=5)
    return metadata


def _load_h5_clip_frames(h5_file: h5py.File, clip_id: str) -> np.ndarray:
    return h5_file['clips'][clip_id]['frames'][...]


def _estimate_mask_quality(mask_stack: np.ndarray) -> str:
    coverage = float(mask_stack.mean())
    if coverage <= 0.0005 or coverage >= 0.75:
        return 'low'
    if coverage <= 0.005 or coverage >= 0.55:
        return 'medium'
    return 'high'


def _background_subtraction_masks(frames: np.ndarray, bg_frames: int = 3, threshold_scale: float = 1.0) -> np.ndarray:
    if frames.ndim != 4:
        raise ValueError(f'Expected [T, H, W, C] frames, got shape {frames.shape}')
    bg_count = min(bg_frames, frames.shape[0])
    background = np.median(frames[:bg_count].astype(np.float32), axis=0)
    masks = []
    fixed_thresh = max(15.0 * threshold_scale, 5.0)

    for frame in frames:
        diff = np.abs(frame.astype(np.float32) - background)
        gray = diff.mean(axis=-1)
        
        binary = (gray >= fixed_thresh).astype(np.uint8) * 255
        
        kernel = np.ones((3, 3), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        masks.append(binary[:, :, None])
    return np.stack(masks, axis=0).astype(np.uint8)


def make_masks(
    rgb_h5_path: str | os.PathLike[str],
    output_h5_path: str | os.PathLike[str],
    metadata_csv: str | os.PathLike[str],
    bg_frames: int = 3,
    threshold_scale: float = 1.0,
    mask_version: str = 'v1',
) -> pd.DataFrame:
    """Build the parallel mask library and update metadata quality tags."""

    rgb_h5_path = Path(rgb_h5_path)
    output_h5_path = Path(output_h5_path)
    metadata_csv = Path(metadata_csv)

    metadata = pd.read_csv(metadata_csv)
    if output_h5_path.exists():
        output_h5_path.unlink()

    updates: list[dict[str, str]] = []
    with h5py.File(rgb_h5_path, 'r') as rgb_h5, h5py.File(output_h5_path, 'w') as mask_h5:
        rgb_clips = rgb_h5['clips']
        mask_clips = mask_h5.create_group('clips')
        for clip_id in metadata['clip_id'].tolist():
            clip_frames = rgb_clips[clip_id]['frames'][...]
            masks = _background_subtraction_masks(clip_frames, bg_frames=bg_frames, threshold_scale=threshold_scale)
            clip_group = mask_clips.create_group(clip_id)
            clip_group.create_dataset('masks', data=masks, compression='gzip', compression_opts=4, shuffle=True)
            clip_group.attrs['clip_id'] = clip_id
            clip_group.attrs['mask_method'] = 'bg_diff_otsu'
            clip_group.attrs['mask_version'] = mask_version
            clip_group.attrs['mask_quality'] = _estimate_mask_quality(masks)
            updates.append(
                {
                    'clip_id': clip_id,
                    'mask_method': 'bg_diff_otsu',
                    'mask_version': mask_version,
                    'mask_quality': clip_group.attrs['mask_quality'],
                }
            )

    update_df = pd.DataFrame(updates)
    metadata = metadata.drop(columns=[c for c in ['mask_method', 'mask_version', 'mask_quality'] if c in metadata.columns], errors='ignore')
    metadata = metadata.merge(update_df, on='clip_id', how='left')
    metadata.to_csv(metadata_csv, index=False)
    return metadata


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='InkDrop preprocessing pipeline')
    subparsers = parser.add_subparsers(dest='command', required=True)

    build = subparsers.add_parser('build-sequences', help='Build RGB canonical clips and metadata')
    build.add_argument('--data-roots', nargs='+', default=['data/kaggle', 'data/youtube'])
    build.add_argument('--output-root', default='data')
    build.add_argument('--fps', type=int, default=25)
    build.add_argument('--size', type=int, default=256)
    build.add_argument('--clip-seconds', type=int, default=20)
    build.add_argument('--overlap-seconds', type=int, default=10)
    build.add_argument('--short-min-seconds', type=int, default=12)
    build.add_argument('--seed', type=int, default=42)
    build.add_argument('--use-gpu', action='store_true', default=True)
    build.add_argument('--cpu-only', action='store_true', help='Disable NVENC even when available')
    build.add_argument('--transform-version', default='v1')
    build.add_argument('--cache-dir', default=None)
    build.add_argument('--trim-manifest', default=None)

    masks = subparsers.add_parser('make-masks', help='Build the parallel mask library')
    masks.add_argument('--rgb-h5', default='data/processed/inkdrop_256.h5')
    masks.add_argument('--output-h5', default='data/processed/inkdrop_256_masks.h5')
    masks.add_argument('--metadata-csv', default='data/processed/metadata.csv')
    masks.add_argument('--bg-frames', type=int, default=3)
    masks.add_argument('--threshold-scale', type=float, default=1.0)
    masks.add_argument('--mask-version', default='v1')

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == 'build-sequences':
        build_sequences(
            data_roots=args.data_roots,
            output_root=args.output_root,
            fps=args.fps,
            size=args.size,
            clip_seconds=args.clip_seconds,
            overlap_seconds=args.overlap_seconds,
            short_min_seconds=args.short_min_seconds,
            seed=args.seed,
            use_gpu=not args.cpu_only and args.use_gpu,
            transform_version=args.transform_version,
            cache_dir=args.cache_dir,
            trim_manifest=args.trim_manifest,
        )
    elif args.command == 'make-masks':
        make_masks(
            rgb_h5_path=args.rgb_h5,
            output_h5_path=args.output_h5,
            metadata_csv=args.metadata_csv,
            bg_frames=args.bg_frames,
            threshold_scale=args.threshold_scale,
            mask_version=args.mask_version,
        )
    else:
        raise ValueError(f'Unsupported command: {args.command}')


if __name__ == '__main__':
    main()