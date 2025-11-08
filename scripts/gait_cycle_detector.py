import os
import sys
#!/usr/bin/env python3
"""Gait cycle detector using MediaPipe BlazePose.

This script processes videos to detect ankle landmarks, computes the
normalized horizontal distance between ankles, detects peaks, and
renders an overlay video with the BlazePose skeleton and a running
gait-cycle counter.

Usage:
    python scripts/gait_cycle_detector.py --input test_videos --output outputs

"""

from pathlib import Path
import argparse
import csv
import logging

import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose


def smooth(signal, kernel_size=5):
    if kernel_size <= 1:
        return signal
    kernel = np.ones(kernel_size) / kernel_size
    return np.convolve(signal, kernel, mode='same')


def find_peaks(signal):
    """Return indices of local maxima above a loose threshold.

    This is intentionally simple; for more robustness consider using
    scipy.signal.find_peaks with prominence and distance.
    """
    peaks = []
    if len(signal) < 3:
        return peaks
    mn = np.nanmean(signal)
    sd = np.nanstd(signal)
    thresh = mn + 0.1 * sd
    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i - 1] and signal[i] > signal[i + 1] and signal[i] > thresh:
            peaks.append(i)
    return peaks


def process_video(video_path: Path, out_dir: Path, smoothing=7):
    """Process a single video and produce overlay video and plot.

    Returns a dict with summary info.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    out_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = out_dir / (video_path.stem + "_overlay.mp4")
    plot_path = out_dir / (video_path.stem + "_distance_plot.png")

    writer = cv2.VideoWriter(str(overlay_path), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                             (width, height))

    pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)

    distances = []
    frames = []

    logging.info("Processing %s (%dx%d @ %.1ffps)", video_path.name, width, height, fps)
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame.copy())

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(image_rgb)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            try:
                lx = lm[mp_pose.PoseLandmark.LEFT_ANKLE].x * width
                rx = lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x * width
                distances.append(abs(lx - rx) / width)
            except Exception:
                distances.append(np.nan)
        else:
            distances.append(np.nan)

    cap.release()
    pose.close()

    distances = np.array(distances, dtype=np.float32)
    # interpolate small nans
    nans = np.isnan(distances)
    if nans.any():
        not_nans = ~nans
        if not_nans.sum() > 0:
            distances[nans] = np.interp(np.flatnonzero(nans), np.flatnonzero(not_nans), distances[not_nans])
        else:
            distances[:] = 0.0

    smooth_d = smooth(distances, kernel_size=smoothing)
    peaks = find_peaks(smooth_d)

    peak_count = len(peaks)
    gait_cycles = int(round(peak_count / 2.0))

    # prepare cumulative peak counts per frame so we can draw a running counter
    peak_flags = np.zeros(len(frames), dtype=int)
    for p in peaks:
        if 0 <= p < len(peak_flags):
            peak_flags[p] = 1
    cumulative_peaks = np.cumsum(peak_flags)

    # draw overlay frames
    pose = mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    for i, frame in enumerate(frames):
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(image_rgb)
        if res.pose_landmarks:
            mp_drawing.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        if peak_flags[i]:
            cv2.circle(frame, (width - 60, 40), 16, (0, 0, 255), -1)
            cv2.putText(frame, "P", (width - 76, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        running_cycles = int(cumulative_peaks[i] // 2)

        # draw counter box top-right
        box_w, box_h = 260, 70
        x0, y0 = width - box_w - 20, 20
        cv2.rectangle(frame, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
        cv2.putText(frame, f"Gait cycles: {running_cycles}", (x0 + 12, y0 + 44), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 0), 2)

        # show running frame index
        cv2.putText(frame, f"frame: {i}", (10, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        writer.write(frame)

    writer.release()
    pose.close()

    # plot distance with peaks
    plt.figure(figsize=(12, 4))
    plt.plot(distances, label='distance (norm)')
    plt.plot(smooth_d, label='smoothed', linewidth=2)
    if peaks:
        plt.scatter(peaks, smooth_d[peaks], color='red', label='peaks')
    plt.title(f"Ankle-distance signal and detected peaks — estimated cycles: {gait_cycles}")
    plt.xlabel('frame')
    plt.legend()
    plt.tight_layout()
    plt.savefig(str(plot_path))
    plt.close()

    # write CSV with count and peaks
    csv_path = out_dir / 'counts.csv'
    write_header = not csv_path.exists()
    with open(csv_path, 'a', newline='') as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(['video', 'frames', 'fps', 'peak_count', 'gait_cycles', 'overlay_path', 'plot_path'])
        w.writerow([video_path.name, len(frames), fps, peak_count, gait_cycles, str(overlay_path), str(plot_path)])

    logging.info("Done %s: frames=%d, peaks=%d, cycles(est)=%d", video_path.name, len(frames), peak_count, gait_cycles)
    return {'video': video_path.name, 'frames': len(frames), 'peak_count': peak_count, 'gait_cycles': gait_cycles,
            'overlay': str(overlay_path), 'plot': str(plot_path)}


def main():
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    parser = argparse.ArgumentParser(description='Detect gait cycles using MediaPipe BlazePose')
    parser.add_argument('--input', '-i', default='test_videos', help='Input video file or folder')
    parser.add_argument('--output', '-o', default='outputs', help='Output folder')
    parser.add_argument('--smoothing', type=int, default=7, help='Smoothing kernel size (odd integer)')
    args = parser.parse_args()

    inp = Path(args.input)
    out_dir = Path(args.output)

    results = []
    if inp.is_file():
        results.append(process_video(inp, out_dir, smoothing=args.smoothing))
    else:
        for ext in ('*.mp4', '*.avi', '*.mov', '*.mkv'):
            for p in sorted(inp.glob(ext)):
                results.append(process_video(p, out_dir, smoothing=args.smoothing))

    # print summary
    print('\nSummary:')
    for r in results:
        print(f"{r['video']}: estimated cycles={r['gait_cycles']} (peaks={r['peak_count']}) — overlay={r['overlay']}")


if __name__ == '__main__':
    main()
