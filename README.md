# 1-AxisBookSupport

1軸送り系を題材にした各巻向けのPythonシミュレーション集です。スクリプトは巻ごとに `scripts/vol1/` から `scripts/vol3/` に分かれており，実行すると対応する `figures/python/vol*/` 以下に図を保存します。

## 構成

- [scripts/vol1/README.md](/home/yuji-chinen/DoujinshiProjects/SupportRepo/001_1-AxisBookSupport/scripts/vol1/README.md): 第1巻。1自由度モデル，PD/PID制御，設計例
- [scripts/vol2/README.md](/home/yuji-chinen/DoujinshiProjects/SupportRepo/001_1-AxisBookSupport/scripts/vol2/README.md): 第2巻。2自由度モデル，周波数応答，ノッチフィルタ
- [scripts/vol3/README.md](/home/yuji-chinen/DoujinshiProjects/SupportRepo/001_1-AxisBookSupport/scripts/vol3/README.md): 第3巻。摩擦，飽和，外乱オブザーバ，サンプリング，パラメータ同定，重力補償

## 実行方法

プロジェクトルートで各スクリプトを直接実行します。

```bash
python scripts/vol1/sim03_pd_positioning.py
python scripts/vol2/sim02_frequency_response_notch.py
python scripts/vol3/run_all_vol3.py
```

## 依存関係

基本的に NumPy と Matplotlib を使います。`scripts/vol2` は README の通り SciPy を使いません。
