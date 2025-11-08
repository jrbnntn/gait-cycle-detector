# Gait cycle detector (BlazePose)

This repository contains a small script that uses MediaPipe BlazePose to detect gait cycles in videos.

Files:

- `scripts/gait_cycle_detector.py`: main script. Processes all videos in `test_videos/`, writes overlay videos and plots into `outputs/`, and appends counts to `outputs/counts.csv`.
- `requirements.txt`: Python dependencies.

Usage (from repository root):

```powershell
# create a venv (optional)
python -m venv .venv
.\.venv\Scripts\Activate
pip install -r requirements.txt
python scripts/gait_cycle_detector.py --input test_videos --output outputs
```

Outputs per video:

- `<video>_overlay.mp4`: video with skeleton overlay and detected peak markers and a running gait-cycle counter.
- `<video>_distance_plot.png`: plot of ankle-distance signal with detected peaks.
- `outputs/counts.csv`: CSV summary with estimated cycle counts.

Notes:

- The script uses a heuristic: it detects peaks in the normalized horizontal distance between left and right ankles. Two peaks are treated as one gait cycle (approx). This works reliably when the person is walking left-to-right or right-to-left and is visible through the frames. For more accurate gait event detection, consider using heel/ankle vertical velocity or dedicated biomechanics algorithms.

- Add a `.gitignore` to exclude `.venv/` and `outputs/` before pushing to GitHub.
