# scripts/vol3

第3巻用のPythonシミュレーション置き場です。各スクリプトは単独実行でき，図は `figures/python/vol3/` に保存されます。

まとめて実行する場合:

```bash
python scripts/vol3/run_all_vol3.py
```

収録スクリプト:

- `sim01_friction_response.py`: 摩擦の有無による位置決め応答
- `sim02_saturation_windup.py`: 入力飽和とアンチワインドアップ
- `sim03_disturbance_observer.py`: 外乱オブザーバの応答
- `sim04_sampling_effect.py`: サンプリング周期の影響
- `sim05_parameter_identification.py`: 最小二乗によるパラメータ同定
- `sim06_vertical_axis_gravity.py`: 鉛直軸と重力補償
- `run_all_vol3.py`: 全スクリプトの一括実行
