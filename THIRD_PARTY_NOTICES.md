# サードパーティ製ソフトウェア・学習済みモデルに関する通知

本リポジトリ（`vid2formation`）は MIT License のもとで公開されていますが、動画解析・人物検出・姿勢推定・再同定・動画処理において、以下の外部オープンソースソフトウェアおよび学習済みモデルを利用します。ご利用にあたっては、それぞれのライセンスおよび利用条件をご確認ください。

## 1. 人物検出・骨格推定・再同定モデル

### YOLOX
- **ライセンス**: Apache License 2.0 (`Apache-2.0`)
- **用途**: 動画フレームからの人物領域検出（HumanArt 学習済み ONNX モデル `yolox_x_8xb8-300e_humanart-a39d44ed`）
- **注意点**: MMPose / OpenMMLab により配布されているモデル重みを利用します。

### YoutuReID / OpenCV Zoo
- **ライセンス**: Apache License 2.0 (`Apache-2.0`)
- **用途**: 人物の外見特徴量抽出による再同定（Re-ID：`person_reid_youtu_2021nov.onnx`）
- **注意点**: OpenCV Zoo リポジトリから取得されます。

### rtmlib および RTMPose-x Halpe26 学習済み重み
- **ライセンス**: `rtmlib` および MMPose のソースコードは Apache License 2.0 (`Apache-2.0`)
- **用途**: 全身 26 点骨格キーポイント推定（Halpe26）
- **注意点**: `rtmlib` のコードは Apache-2.0 ですが、**RTMPose-x Halpe26 の学習済み重みには、学習データセット（COCO / Halpe 等）に由来する利用条件が含まれます。商用利用や再配布を行う場合は、必ず元データセット（COCO / Halpe）および配布元の利用規約もあわせてご確認ください。**

## 2. 高精度追跡モード（任意導入）

### SAM 2 (Segment Anything Model 2)
- **ライセンス**: Apache License 2.0 (`Apache-2.0`)
- **用途**: `--with-samurai` オプション指定時（`.venv_samurai` 環境での高精度一人追跡モード使用時のみ）に使用するセグメンテーション・追跡モデル（`sam2.1_hiera_base_plus.pt`）。

### SAMURAI
- **ライセンス**: MIT License / Apache License 2.0（構成ファイル・組み込みコードのライセンスに準拠）
- **用途**: 任意の高精度追跡モード使用時のみ `models/samurai` に導入されます。標準モードのみを利用する場合は導入不要です。

## 3. 動画エンコード・メタデータ取得

### FFmpeg (`ffmpeg` / `ffprobe`)
- **ライセンス**: LGPL v2.1 以降 または GPL v2 以降（ビルド構成により異なります）
- **注意点**: **本リポジトリは FFmpeg のバイナリを一切同梱していません。** 利用者自身の環境にインストールされた `ffmpeg` および `ffprobe` コマンドを外部プロセスとして呼び出す方式を採用しています。FFmpeg は利用者ご自身の責任でインストール・管理してください。
