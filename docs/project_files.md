# プロジェクトのファイル構成とパイプライン仕様

各曲の作業データ・設定・中間ファイル・出力動画は `projects/<曲>/` に保存されます。  
フォルダの解決や設定・進捗・処理時間の読み書きは `app/pipeline/project.py` の `Work` クラスを通じて行われます。

各パイプラインスクリプトは単体で `python app/pipeline/<script>.py --work <曲> [...]` として実行でき、Web サーバー（`app/server.py`）からは `POST /api/job`（`{work, job, args}`）経由でバックグラウンド実行されます。

---

## フォルダ構成

```text
vid2formation/
├── app/
│   ├── server.py               # ローカル Web サーバー
│   ├── render_video.py         # 縦型 1080x1920 完成動画レンダラー
│   └── pipeline/               # 各段階の CLI / パイプライン処理
│       └── *.py
├── web/                        # ブラウザ UI（HTML / JS）
│   ├── index.html              # 曲選択画面（1階層目）
│   ├── home.html               # 編集ホーム（2階層目）
│   ├── trim.html               # 段階 1: トリミング画面
│   ├── register.html           # 段階 3: 人の登録画面
│   ├── clash.html              # 段階 3: 登録の警告確認画面
│   ├── verify.html             # 段階 3.5 / 5.5: 同一人物・要確認箇所の確認画面
│   ├── floor.html              # 段階 4: 床グリッド調整画面
│   └── editor.html             # 段階 6: フォーメーション編集画面
├── videos/
│   ├── raw/                    # 左右反転前の元動画
│   ├── flipped/                # 左右反転済みの動画
│   └── trimmed/                # 段階 1 でトリミング後の動画
└── projects/
    └── <曲>/                   # 曲ごとのプロジェクトフォルダ
```

---

## 段階の名前（`設定.json` の `"段階"` キー）

`設定.json` の `"段階"` マップおよび実行時間の記録には、以下の段階名が使用されます。

- `0 素材`
- `1 トリミング`
- `2 人を見つける`
- `3 人の登録`
- `3.5 同じ人かの確認`
- `3.9 カメラの動き`
- `4 床`
- `5 全員を追う`
- `5.5 自信が持てない所の確認`
- `6 フォーメーション`
- `7 完成動画`

進捗状況は `w.progress(...)` で `処理.json` に記録され、ユーザーからの問題報告や改善記録は `app/pipeline/progress_log.py` を通じて保存されます。

---

## Web サーバー API（`app/server.py`）

- `GET /api/songs`: 登録済み曲一覧の取得
- `GET /api/work?work=<曲>`: 曲の `設定.json`、現在の処理状況、実行中ジョブ、かかった時間の取得
- `GET /api/records?work=<曲>`: 改善の記録（報告一覧）の取得
- `POST /api/work/create`: 新規プロジェクト作成
- `POST /api/job`: `app/pipeline/<job>.py --work <曲> <args>` の非同期実行
- `POST /api/report`: 問題報告・メモの記録
- `POST /api/work/save`: `projects/<曲>/` への JSON 保存（`*の答え.json` および `床の調整.json` 用。上書き前の版は `履歴/` に退避）
- `GET /projects/<曲>/<ファイル>`: プロジェクト内のファイルや確認用画像の取得

画面遷移は 3 階層構成です：`web/index.html`（曲選択）→ `web/home.html?work=<曲>`（編集ホーム）→ `web/<画面>.html?work=<曲>`（各作業画面）。共通ヘッダーナビゲーションは `web/nav.js` が提供します。

---

## 生成ファイル一覧（`projects/<曲>/` 配下など）

| ファイル | 生成元 | 内容・仕様 |
|---|---|---|
| `設定.json` | `project.py` / `select_media.py` / `trim_video.py` | 曲名・使用動画パス・元動画・トリミング範囲（開始・終了・元の長さ）・fps・コマ数・幅・高さ・表示ラベル・各段階の完了時刻・**名前**（`[[名前, 絵文字], ...]`、段階 3 で登録） |
| `videos/trimmed/<曲>_トリミング後.mp4` | `trim_video.py`（段階 1、不要なら未作成） | 反転動画から開始〜終了を切り出した動画。トリミングを実行すると `設定.json` の動画パスがこちらに切り替わり、段階 2 以降で使用されます |
| `人.npz` | `detect_people.py`（段階 2） | 検出信頼度 0.3（`--det-thr`）以上の候補（1コマ最大 20人、信頼度降順）。`t`, `frame`, `n`, `box`, `det`, `kp`(Halpe26), `feat`(768次元 f16), `hair`, `shoe`, `fps`, `step` などを保持。人物候補は `(k, j)`（コマ番号, コマ内インデックス）で参照されます |
| `人_低め_0.02.npz` | `detect_people.py`（段階 2、`人.npz` と同時生成） | 信頼度 0.02（`--low-thr`）以上・1コマ最大 30人の候補セット。先頭には `人.npz` と同じ 0.3 以上の候補が同じ `(k, j)` で並び、0.3 未満の弱い候補は追跡時の補助候補として使用されます |
| `かたまり.json` / `仲間.json` | `detect_people.py`（段階 2） | 連続フレームで結んだトラックレット（かたまり）と、見た目特徴でまとめたグループ（仲間）の情報 |
| `登録の候補.json` | `register_people.py`（段階 3） | 仲間ごとの代表画像（`確認/登録/*.jpg`）と名前の候補一覧 |
| `登録の答え.json` | `web/register.html` | ユーザーが割り当てた `名前` 一覧と各仲間番号への紐付け（`"分からない"` / `"人ではない"` を含む） |
| `登録.json` | `register_people.py --apply` | `名前` ごとの仲間番号リスト（同名の仲間は統合）および、重複・未登録・人数不足などを通知する `"知らせ"` 情報 |
| `見本.json` | `register_people.py --apply` / `verify_same.py --apply` | 各メンバーの代表的な参照フレーム・バウンディングボックス一覧 |
| `同じ人かの確認の候補.json` | `verify_same.py`（段階 3.5） | 同一人物かどうかをユーザーに確認するための候補画像と判定理由一覧 |
| `同じ人かの確認の答え.json` | `web/verify.html` | 確認画面での回答（`"合っている"` / `"違う"`、および正しい人物や `"隠れている"` 等の指定） |
| `確定.json` | `verify_same.py --apply` / `verify_unsure.py --apply` | 追跡時に確実な手がかりとして扱う確定・非該当・遮蔽フレームの制約情報 |
| `カメラの動き.json` | `camera_motion.py`（段階 3.9） | 動画内のカメラズーム・パン・チルトの自動解析結果 |
| `床.json` | `align_floor.py`（段階 4） | 映像座標から 2D ステージグリッドへのホモグラフィ行列 `H`、カメラパラメータ、自動推定および手動調整結果。`web/editor.html` と `build_formation.py` が参照します |
| `床の調整.json` | `web/floor.html` | ユーザーが床調整画面で設定した焦点・部屋パラメータ・4隅の対応点 |
| `{名前}_追跡.json` | `track_all.py`（段階 5） | メンバーごとの追跡結果（時刻 `t`、バウンディングボックス `box`、状態 `state`、確信度など） |
| `ぶつかり.json` | `track_all.py`（段階 5） | 交差・重なりで補正した区間および未解決の衝突区間 |
| `自信が持てない所の候補.json` / `自信が持てない所の確認の答え.json` | `verify_unsure.py` / `web/verify.html`（段階 5.5） | 追跡結果のうち確信度が低い区間の確認用候補とユーザー回答 |
| `決め直す.json` | `verify_unsure.py --apply` | 修正を反映して再追跡する対象メンバー一覧（`track_all.py --names-file 決め直す.json` で再実行） |
| `フォーメーション.json` | `build_formation.py` / `polish_formation.py` / `web/editor.html`（段階 6） | 2D フォーメーション区間・各人の位置・信頼度（`conf`）・画面外情報（`offscreen`）・センター（`center`）・不要フラグ（`unneeded`）・レビュー済み時刻（`reviewedUntil`）・完了フラグ（`humanDone`）を保持。更新前の版は `履歴/` に保存されます |
| `追跡枠.json` | `build_formation.py`（段階 6） | 各時刻・各メンバーの追跡バウンディングボックスと検出スコア。`web/editor.html` 上での動画オーバーレイ表示に使用されます |
| `枠の答え.json` | `web/editor.html` | 編集画面でユーザーが手動修正したバウンディングボックスの記録 |
| `仕上げ/<曲>_完成_<日時>.mp4` | `export_video.py` / `app/render_video.py`（段階 7） | 1080x1920 縦型の完成動画 |
| `かかった時間.json` / `処理.json` / `記録.jsonl` | `project.py` / `progress_log.py` | 各段階の処理時間・現在の進捗状態・報告ログ |

---

## ステージグリッドの仕様

フォーメーション編集画面（`web/editor.html`）での操作性を保つため、ステージグリッドのマス目数（左右方向 `±6.5` マス、奥行き方向）は固定としています。異なる広さの練習室・ステージの動画を使う場合は、`web/floor.html` で実際の床の 4 隅に合わせてグリッドを引き伸ばすことで対応します。
