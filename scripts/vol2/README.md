# scripts/vol2

第2巻用のPythonシミュレーション置き場。

## 実行方法

プロジェクトルートで次のように実行する。

```bash
python scripts/vol2/sim01_free_response_2dof.py
python scripts/vol2/sim02_frequency_response_notch.py
python scripts/vol2/sim03_closed_loop_notch.py
```

生成された図は次のディレクトリに保存される。

```text
figures/python/vol2/
```

## ファイル

- `common_2dof.py`: 2自由度モデル，RK4，周波数応答，ノッチフィルタの共通関数
- `sim01_free_response_2dof.py`: 初期相対変形からの自由応答
- `sim02_frequency_response_notch.py`: 周波数応答とノッチフィルタ
- `sim03_closed_loop_notch.py`: ノッチフィルタなし・ありの閉ループ比較

NumPy と Matplotlib だけに依存する。SciPy は使わない。
