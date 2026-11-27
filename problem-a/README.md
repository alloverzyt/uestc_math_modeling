# UESTC MCM Simulation — Problem A

Single-transmitter, multiple-receiver radar ranging and imaging. `src_A/` contains the Python pipeline. `results_A/` contains calibration and ranging tables, numerical summaries, reconstructed volumes, plots, and the Chinese working report. The report records exploratory interpretations and should be read alongside the generated results.

## Reproduce

Use Python 3.11 with NumPy, pandas, Pillow, and opencv-python-headless. Run the following commands from this directory after placing the organizer-supplied A-problem attachment tree at `竞赛题目/A 题：单发多收下的雷达信号处理及成像问题/附件/`. Script 2 reads the calibration produced by script 1, and script 3 reads outputs from both. The plotting module uses Windows fonts when available.

```sh
python src_A/q1_calibration_ranging.py
python src_A/q2_2d_imaging.py
python src_A/q3_3d_imaging.py
```
