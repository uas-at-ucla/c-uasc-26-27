"""Extract frames from flight videos into a label-format-v2 dataset.

For real footage without the green X: every frame is labeled target-absent
(scene_type=absent, source=real), so the dataset measures false positives on
real backgrounds. Altitude comes from the QGroundControl telemetry subtitle
file (.ass) with the same name as the video, when present.

Usage (from the repo root):
    python green_x/extract_video_frames.py \
        --videos ../data/real/2026-11-21_flyday/raw/*.mkv \
        --out ../data/real/2026-11-21_flyday/frames_1fps \
        --every-s 1.0 --min-alt-m 5

Each video becomes one session (session_id = video file name), so evaluation
and any later train/test split can keep whole flights together.
"""

import argparse
import csv
import re
from pathlib import Path

import cv2

FIELDS = [
    'filename', 'source', 'session_id', 'scene_type', 'width', 'height',
    'target_present', 'x', 'y', 'occluded', 'truncated',
    'bbox_xmin', 'bbox_ymin', 'bbox_xmax', 'bbox_ymax',
    'altitude_m', 'video', 'time_s', 'frame_index',
]

DIALOGUE = re.compile(
    r'^Dialogue:\s*[^,]*,(\d+):(\d+):([\d.]+),(\d+):(\d+):([\d.]+),.*?'
    r'pos\(305,1075\)\}(-?[\d.]+) ft'
)


def read_altitudes(ass_path):
    """Return sorted (start_s, end_s, altitude_m) from a QGC telemetry .ass file."""
    readings = {}
    for line in ass_path.read_text(errors='ignore').splitlines():
        m = DIALOGUE.match(line)
        if m:
            h0, m0, s0, h1, m1, s1, feet = m.groups()
            start = int(h0) * 3600 + int(m0) * 60 + float(s0)
            end = int(h1) * 3600 + int(m1) * 60 + float(s1)
            readings[start] = (start, end, float(feet) * 0.3048)
    return [readings[k] for k in sorted(readings)]


def altitude_at(readings, t):
    for start, end, alt in readings:
        if start <= t < end:
            return alt
    return None


def extract(video, out_images, every_s, min_alt, image_format):
    ass = video.with_suffix('.ass')
    readings = read_altitudes(ass) if ass.exists() else []
    cap = cv2.VideoCapture(str(video))
    header_fps = cap.get(cv2.CAP_PROP_FPS)

    # Use each frame's own timestamp: the header frame rate can be wrong
    # (QGC recordings report 30 fps but decode at about 25 fps).
    rows, index, next_t, skipped_low, skipped_untimed = [], 0, 0.0, 0, 0
    t, previous_t, fallback = 0.0, -1.0, False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not fallback and index > 0 and stamp <= previous_t:
            fallback = True  # timestamps unusable; fall back to the header rate
        if fallback:
            if not header_fps or header_fps <= 0:
                raise RuntimeError(f'{video}: no usable timestamps or frame rate')
            t = index / header_fps
        else:
            t = stamp
        previous_t = stamp
        if t + 1e-9 >= next_t:
            next_t += every_s
            alt = altitude_at(readings, t) if readings else None
            if readings and alt is None:
                skipped_untimed += 1  # outside the telemetry, altitude unknown
            elif min_alt is not None and alt is not None and alt < min_alt:
                skipped_low += 1
            else:
                name = f'{video.stem}_f{index:05d}.{image_format}'
                cv2.imwrite(str(out_images / name), frame)
                h, w = frame.shape[:2]
                row = {k: '' for k in FIELDS}
                row.update({
                    'filename': name, 'source': 'real', 'session_id': video.stem,
                    'scene_type': 'absent', 'width': w, 'height': h,
                    'target_present': 0, 'occluded': 0,
                    'altitude_m': '' if alt is None else round(alt, 2),
                    'video': video.name, 'time_s': round(t, 3), 'frame_index': index,
                })
                rows.append(row)
        index += 1
    cap.release()

    note = f'altitude from {ass.name}' if readings else 'no telemetry'
    timing = ('header frame rate' if fallback else
              f'timestamps, {t:.1f} s, about {(index - 1) / t:.2f} fps decoded'
              if t > 0 else 'timestamps')
    print(f'{video.name}: {index} frames read, {len(rows)} saved, '
          f'{skipped_low} skipped below {min_alt} m, '
          f'{skipped_untimed} outside telemetry ({note}; {timing}; '
          f'header says {header_fps:.2f} fps)')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--videos', nargs='+', required=True)
    parser.add_argument('--out', required=True, help='dataset folder to create')
    parser.add_argument('--every-s', type=float, default=1.0,
                        help='seconds between saved frames')
    parser.add_argument('--min-alt-m', type=float, default=None,
                        help='skip frames below this altitude (takeoff/landing)')
    parser.add_argument('--format', choices=['png', 'jpg'], default='png',
                        help='png avoids adding a second round of compression')
    args = parser.parse_args()

    out = Path(args.out)
    images = out / 'images'
    if (out / 'labels.csv').exists():
        raise SystemExit(f'{out}/labels.csv already exists; choose a new --out')
    images.mkdir(parents=True, exist_ok=True)

    rows = []
    for video in sorted(Path(v) for v in args.videos):
        rows.extend(extract(video, images, args.every_s, args.min_alt_m, args.format))

    with (out / 'labels.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {len(rows)} frames to {out}')


if __name__ == '__main__':
    main()
