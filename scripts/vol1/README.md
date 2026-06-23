# scripts/vol1

第1巻用のPythonシミュレーション置き場です。各スクリプトは単独実行でき，図は `figures/python/vol1/` に保存されます。

実行例:

```bash
python scripts/vol1/sim01_free_response.py
python scripts/vol1/sim02_force_step_response.py
python scripts/vol1/sim03_pd_positioning.py
python scripts/vol1/sim04_pid_disturbance.py
python scripts/vol1/sim05_design_example.py
```

収録スクリプト:

- `sim01_free_response.py`: 1自由度送り軸モデルの自由応答
- `sim02_force_step_response.py`: ステップ力入力に対する位置・速度応答
- `sim03_pd_positioning.py`: PD制御による位置決め応答と減衰比の比較
- `sim04_pid_disturbance.py`: 一定外乱下でのPD制御とPID制御の比較
- `sim05_design_example.py`: 付録Dに対応した等価質量計算と制御器設計例

NumPy と Matplotlib だけに依存します。
