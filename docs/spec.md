# 仕様書(実装の現状と続きを作るための説明)

- 対象: `dev` ブランチ(コミット `5b34dc2` 時点)
- 作成日: 2026-12-14
- 読者: このリポジトリで続きを実装する AI エージェント・開発者
- 先に `CLAUDE.md`(作業ルール・git 運用)と `docs/requirements.md`(資料ベースの要件)を読むこと。
- 表記: 「【コード】」はコードから読み取った事実、「【ユーザー】」はユーザー(実習者)から聞いた情報、「【推測】」は推測・解釈で未確認のもの。印が無い説明は【コード】の要約。

## 1. 目的と現在の実装範囲

製品(部品)を USB カメラで撮影し、姿勢補正・トリミング・リサイズを自動で行い、pptx レポートを自動作成するアプリを作る実習。要件の詳細は `docs/requirements.md`。

| 工程 | 状態 |
|---|---|
| 撮影(実機カメラ / スタブカメラ) | 実装済み |
| 姿勢補正(回転) | 実装済み。ただし既知の問題あり(7章) |
| トリミング | **未実装** |
| リサイズ | **未実装** |
| pptx レポート作成 | **未実装** |

【ユーザー】このコードは、ユーザーが以前に作った実装を記憶をもとに再現したもの。処理順などは訂正済みだが、他にも元実装と違う点が残っている可能性がある。元実装のフローと今の実装との違いは `docs/original_flow.md`。

## 2. フォルダ構成

```
app/
  main.py                    CLI の入口(ウィンドウ表示・キー入力はここだけ)
  config/settings.py         設定値(dataclass)
  service/                   サービス層(main.py から呼ばれる中継)
    capture_service.py       撮影
    correction_service.py    補正(process を順に呼ぶ・debug PNG 保存)
    factory.py               設定からサービスを組み立てる
  hardware/camera/           カメラ
    interface.py             抽象クラス CameraInterface
    real.py                  RealCamera(cv2.VideoCapture)
    stub.py                  StubCamera(画像フォルダを順に返す)
  process/                   画像処理(純粋な関数)
    preprocess.py            グレー化・ぼかし・Canny・クロージング
    rotation.py              点群抽出・minAreaRect・角度・回転
  utils/image_io.py          画像の読み書き(日本語パス対策)
asset/stub/level_0/          スタブ用画像(簡単なサンプル4枚、動作確認用)
asset/stub/level_1/          難しいテスト画像14枚+正解 ground_truth.csv
asset/stub/level_2/          もっと難しいテスト画像17枚+正解 ground_truth.csv(中心座標つき)
tools/                       サンプル画像生成・角度評価ツール
export/                      出力先(git 管理外)
docs/                        要件・仕様書・元実装の記録
```

- 【ユーザー】`src/` は使わず、すべて `app/` の下に置く。出力は `export/`、スタブ画像は `asset/stub/`(【ユーザー】難易度別に `level_0` 〜 `level_2` のフォルダに分ける)。

## 3. 層の責務と依存の向き

```
app/main.py ──▶ service ──▶ hardware(camera)
                   │  └──▶ process
                   └──▶ config / utils
```

| 層 | 責務 | 依存してよいもの |
|---|---|---|
| `main.py` | 引数解析、プレビューウィンドウ表示、キー入力、結果の表示 | `service`、`config`(と OpenCV の画面表示) |
| `service` | 【ユーザー】main.py(将来は GUI の route など)から直接 hardware / process を触らせないための中継。画面や入力方法に依存しない | `hardware`、`process`、`config`、`utils` |
| `hardware` | 機器の操作。今はカメラのみ。interface / real / stub に分ける | `utils`(stub の画像読み込み) |
| `process` | 個々の画像処理。numpy 配列を受け取り返すだけで、ファイル入出力や設定の読み込みはしない | OpenCV / numpy のみ |
| `config` | 設定値の dataclass | なし |
| `utils` | 画像の読み書き | OpenCV / numpy のみ |

守ること:
- main.py から `hardware` / `process` を直接 import しない。新しい処理は service にメソッドを足して呼ぶ。
- service に `cv2.imshow` やキー入力を入れない(【ユーザー】将来 GUI を追加するとき、main.py が呼んでいるサービスを route などから呼ぶため)。
- 機器の実装を選ぶのは `service/factory.py`。呼び出し側は RealCamera / StubCamera を知らなくてよい。
- 【コード】例外: `CaptureService.capture()` は `isinstance(camera, StubCamera)` で分岐して次の画像に進めている。interface に無い操作を service が知っている状態。【推測】interface に「撮影したことを通知する」メソッドを足すと分岐を消せる。

## 4. 主要な API

### 4.1 hardware/camera

`CameraInterface`(ABC): `open()` / `read() -> BGR画像` / `close()`、`with` 文に対応。

- `RealCamera(index)`: `cv2.VideoCapture(index)`。解像度・フォーカス・露出などは設定していない(カメラの既定値のまま)。
- `StubCamera(image_dir)`: `open()` でフォルダ直下の `.png/.jpg/.jpeg/.bmp` を名前順に全部読む(サブフォルダは読まない。難易度ごとに `asset/stub/level_N` を指定する)。`read()` は同じ画像を返し続け、`next()` で次へ(最後の次は先頭に戻る)。

### 4.2 service

- `CaptureService(camera, shots)`: `start()` / `stop()` / `preview()`(表示用フレーム) / `capture()`(1枚保持) / `count` / `done` / `images() -> [("shot01", img), ...]`
- `CorrectionService(process_config, run_dir, save_debug)`: `correct(name, img) -> CorrectionResult` / `correct_all([(name, img)])` / `correct_files([path])`(名前はファイル名の stem)
- `CorrectionResult`: `name`, `image`(回転後。エッジが無ければ元画像), `angle`(度、エッジ無しなら None), `output_path`
- `factory.py`: `create_capture_service(config)`, `create_correction_service(config, run_dir)`, `new_run_dir(config)`(`export/<YYYYmmdd_HHMMSS>`)

### 4.3 process

- `preprocess.to_gray`, `gaussian_blur(gray, ksize)`, `canny(gray, t1, t2)`, `closing(img, ksize)`(全1のカーネルで MORPH_CLOSE)
- `rotation.all_edge_points(edges)`(`cv2.findNonZero`), `largest_contour_points(edges)`(無効化中), `min_area_rect(points)`, `long_side_angle(rect)`, `draw_rect(img, rect)`, `rotate(img, angle, center)`

## 5. 補正の処理フロー

```
入力画像(BGR)
 → 00_original 保存
 → グレースケール                     01_gray
 → [ガウスぼかし 5x5]  ※無効化中      02_blur(有効時のみ出力)
 → Canny(50, 150)                     03_canny
 → エッジ画像にクロージング 5x5        04_closing
 → 全エッジ点を取得(輪郭抽出は無効化中)
 → 全点を覆う minAreaRect             05_minarearect(元画像に赤枠)
 → 長辺の角度を求めて回転             06_rotated
 → export/<日時>/<名前>_rotated.png に保存
```

各段階の補足:
- ぼかし: 【ユーザー】無効化している理由は、実写では輪郭がすでに弱く、ぼかすと後のエッジ検出で輪郭が取れなくなったため。
- 処理順: 【ユーザー】Canny の後にクロージング(最初の再現では逆だったのを訂正済み)。クロージングは途切れたエッジをつなぐ目的。
- 輪郭抽出(`findContours` で最大輪郭): 【コード】`use_contours=False` で無効。コメントに「実習では上手くいかなかった」とある。代わりに**全エッジ点**を使うため、背景にエッジが出ない前提になっている。
- 角度: `boxPoints` の隣り合う2辺のうち長い方の向きを `atan2` で求め、-90〜90度に収める。画像座標(y 下向き)なので、正の値は見た目で時計回りの傾き。部品の頭と尾の向き(180度の違い)は区別しない。
- 回転: `cv2.getRotationMatrix2D(長方形の中心, angle, 1.0)` で回転(OpenCV では正の角度が反時計回りなので、傾きが打ち消されて長辺が水平になる)。はみ出さないようキャンバスを広げ、余白は端の画素で埋める(`BORDER_REPLICATE`)。よって出力サイズは入力と異なる。
- エッジが1点も無いときは回転せず元画像をそのまま `_rotated.png` として保存し、`angle=None`。

## 6. 設定値(app/config/settings.py)

【コード】すべて dataclass の既定値。【ユーザー/推測】数値は再現時の推測値で、実機では未調整。

| 設定 | 既定値 | 意味 |
|---|---|---|
| `AppConfig.shots` | 2 | 撮影回数 |
| `CameraConfig.index` | 0 | カメラ番号 |
| `CameraConfig.use_stub` | False | スタブカメラを使うか |
| `CameraConfig.stub_dir` | `asset/stub/level_0` | スタブの画像フォルダ |
| `ProcessConfig.use_gaussian_blur` | False | ぼかし(無効化中) |
| `ProcessConfig.use_contours` | False | 輪郭抽出(無効化中) |
| `ProcessConfig.gaussian_ksize` | (5, 5) | ぼかしのカーネル |
| `ProcessConfig.closing_ksize` | (5, 5) | クロージングのカーネル |
| `ProcessConfig.canny_threshold1/2` | 50 / 150 | Canny の閾値 |
| `OutputConfig.root` | `export` | 出力先 |
| `OutputConfig.save_debug` | True | debug PNG を残すか |

設定ファイルの読み込み機能は無い。変更はコードの既定値か、main.py の引数(`--shots`, `--out`, `--camera`, `--stub`)で行う。

## 7. 出力

```
export/<YYYYmmdd_HHMMSS>/
  <名前>_rotated.png            回転後の画像
  debug/<名前>_00_original.png  … <名前>_06_rotated.png(上の処理フロー参照)
export/eval/<日時>/             tools/eval_angle.py の出力(debug/、result.csv、overview.png)
```

- `<名前>` は撮影なら `shot01`, `shot02`…、画像ファイル指定ならファイル名(拡張子なし)。
- 画像の読み書きは `utils/image_io.py` を使う(`cv2.imread/imwrite` は Windows の日本語パスで失敗することがあるため `imdecode/imencode` 経由)。

## 8. 実行方法

環境(【ユーザー/過去の作業記録】): Windows、作業フォルダ内の `.venv`、Python 3.14、opencv-python。外部ライブラリは OpenCV(numpy は依存で入る)のみ。

```bat
setup.bat                                                   rem .venv を作り requirements.txt を入れる
.venv\Scripts\python -m app.main --camera 0 --shots 2       rem 実機カメラ。SPACE で撮影、ESC で中断
.venv\Scripts\python -m app.main --stub --shots 2           rem スタブカメラ(asset/stub/level_0)。--stub asset\stub\level_2 なども可
.venv\Scripts\python -m app.main --images asset\stub\level_1\*.png  rem 画像を直接加工(ワイルドカードは glob で展開)
.venv\Scripts\python tools\eval_angle.py                    rem 難しい画像(level_1)で角度誤差を評価。フォルダ指定で level_2 も
```

自動テスト(pytest など)は無い。動作確認は上のコマンドと debug PNG、評価ツールで行う。

## 9. テスト画像と評価ツール

| 場所 | 作るツール | 用途 |
|---|---|---|
| `asset/stub/level_0/sample_tilt_*.png`(4枚) | `tools/make_sample.py` | 青背景に灰色の長方形。**動作確認用のみ** |
| `asset/stub/level_1/d01〜d14_*.png` | `tools/make_difficult_sample.py` | 排気センサのノズル風の細長い金属部品。縁の溶け込み・白飛び・ボケ・影・映り込み・背景の反射・ホコリを再現。正解角度は `ground_truth.csv` とファイル名末尾(`_a+35` など) |
| `asset/stub/level_2/e01〜e17_*.png` | `tools/make_level2_sample.py` | level_1 と同じ部品で、さらに: 部品に青背景が大きく映り込み色も明るさも背景と同じになる、画像の端で切れる、撮影ボックスの壁が写る、ホコリ・糸くずが部品に接する、照明ムラ(白っぽく飛ぶ)とケラレ、ピントずれ+ノイズ+白飛び+JPEG 圧縮、境界の角度(0・±0.5・45・±89.5・90度)、背景の一部が青白く反射(離れている・接している・部品より広い・筋状。e13〜e17)。`ground_truth.csv` に正解角度と、写っている部品の形の minAreaRect の中心(`center_x`, `center_y`)がある |

- 【ユーザー】簡単なサンプル(`asset/stub/level_0`)の加工結果は実写と比べてきれいすぎ、動作確認にしかならない。**精度の評価には `asset/stub/level_1/`・`level_2/` か実写を使うこと。**
- 【ユーザー】実際の撮影条件: ライトが強く反射光が多い。輪郭の一部が背景と輝度差が無くなる。部品は排気センサのノズルのような細長い形状。
- 【推測】level_1・level_2 の画像も合成なので、実写の難しさを正しく再現できているとは限らない。実写での確認が最終的な判断基準。
- `tools/eval_angle.py [フォルダ]`: app の既定設定のまま `CorrectionService` で全画像を処理し、正解との誤差(180度の違いは同じとみなす)を表示。処理自体は変更しない。

### 参考: dev(5b34dc2)での評価結果

この仕様書の作成時に、dev のコードのコピーで `tools/eval_angle.py` を実行した結果(実行環境は Windows 本体ではなく作業用の Linux 環境。OpenCV のバージョンが違うと数値が多少変わる可能性あり)。

| 画像 | 正解 | 検出 | 誤差 |
|---|---:|---:|---:|
| d01_clean | +20.0 | +19.98 | -0.02 |
| d02_rim_one_side | 0.0 | 0.00 | 0.00 |
| d03_rim_both | +90.0 | +90.00 | 0.00 |
| d04_highlight_clip | +35.0 | +34.99 | -0.01 |
| d05_rim_and_highlight | -1.0 | -1.41 | -0.41 |
| d06_defocus | -60.0 | -58.47 | +1.53 |
| d07_depth_blur | +89.0 | +85.98 | -3.02 |
| d08_shadow | -15.0 | -11.77 | +3.23 |
| d09_reflection | +1.0 | +0.97 | -0.03 |
| d10_glare | +60.0 | +59.93 | -0.07 |
| **d11_dust** | +45.0 | -9.34 | **-54.34** |
| d12_mixed | -88.0 | -88.18 | -0.18 |
| **d13_mixed(ホコリ入り)** | +2.0 | -58.74 | **-60.74** |
| d14_mixed | -55.0 | -55.08 | -0.08 |

簡単なサンプル4枚は誤差 0.1度未満(動作確認として正常)。

### 参考: level_2 での3方式の評価(2026-12-14)

dev(caf8e82)の画像で、`feature/compare-3way`(3d62af4)の3方式を作業用の Linux 環境で動かした結果。角度の誤差[度]と、括弧内は正解の中心(写っている部品の形の minAreaRect の中心)とのずれ[px]。

| 画像 | 正解 | 今のフロー | ぼかしあり | HSV |
|---|---:|---:|---:|---:|
| e01 青の映り込み | 0 | -3.08 (4) | -3.43 (5) | 0.00 (0) |
| e02 青の映り込み・縦 | +90 | +0.29 (4) | 0.00 (0) | 0.00 (0) |
| e03 画像の端で切れる | +45 | 0.00 (0) | 0.00 (1) | 0.00 (1) |
| **e04 ボックスの壁+端で切れる** | -89.5 | **+88.62** (3) | **+88.63** (3) | **+89.50** (28) |
| e05 糸くず・ホコリが接する | -45 | -3.69 (61) | -3.69 (47) | +0.54 (5) |
| e06 照明ムラ・ケラレ | +0.5 | +0.31 (0) | +0.31 (0) | -0.50 (62) |
| **e07 ボケ+ノイズ+白飛び+JPEG** | +89.5 | **+37.49** (38) | +0.50 (11) | +0.50 (8) |
| e08 濃く長い影 | +30 | +0.07 (0) | -4.17 (2) | +2.47 (33) |
| e09 全部入り | 0 | +1.72 (35) | -3.82 (15) | 0.00 (5) |
| e10 全部入り・下端で切れる | +90 | 0.00 (7) | 0.00 (8) | 0.00 (5) |
| **e11 全部入り・壁あり** | +45 | **+44.12** (52) | **+44.12** (52) | **+45.00** (284) |
| e12 全部入り | -0.5 | -5.34 (21) | -5.11 (6) | +1.61 (28) |
| e13 青白い反射(離れている) | +20 | -3.94 (77) | +0.22 (1) | +0.56 (0) |
| e14 青白い反射(接している) | -70 | +4.61 (31) | +2.04 (2) | -0.02 (1) |
| e15 青白い反射(部品より広い) | 0 | 0.00 (0) | +0.74 (3) | **+9.73** (21) |
| **e16 青白い反射の筋** | +90 | **-47.77** (14) | **-47.77** (13) | **-47.74** (5) |
| e17 青白い反射の全部入り | +45 | -3.39 (38) | -2.26 (40) | **-7.10** (21) |

- 撮影ボックスの壁が写ると、3方式とも壁の縁(または壁の塊)を部品と取り違えて大きく外れる(e04, e11)。
- 青白い反射: 画面を横切る筋は3方式とも大きく外れる(e16)。部品より広い反射は HSV で部品と一体の塊になり約10度ずれる(e15)。e13〜e17 は 0b6a63a の後に追加。
- HSV は角度に強いが、照明ムラ・影・映り込みで中心が数十 px ずれることがある(e06, e08, e12)。

## 10. 既知の問題

1. **背景のホコリ・糸くずで角度が大きくずれる**(上表の d11, d13)。【コード】全エッジ点で minAreaRect を取るため、部品から離れた1点でも長方形が引っ張られる。
2. ボケ・影がある画像で ±3度程度ずれる(d07, d08)。【推測】影の縁やボケた輪郭がエッジとして拾われ、長方形がずれるため。
3. 【過去の作業記録】処理順を Canny → クロージングに直した結果、以前(グレー画像にクロージングしていた順)よりノイズに弱くなった。ぼかしを有効にすると改善するが、【ユーザー】実写ではぼかすと輪郭が取れなくなるため使えない。
4. 実機カメラの設定(解像度・フォーカス・露出)をアプリから固定していない。【推測】撮影ごとの品質のばらつきの原因になりうる。
5. 実写での検証はまだ無い。パラメータ(Canny 閾値、カーネルサイズ)は推測値。

【推測】対策の候補(未実装・未評価): 小さい連結成分を捨ててから minAreaRect を取る、青背景との色の差(HSV)で部品のマスクを作る、最大の連結成分だけを使う、など。方式を比べるときは CLAUDE.md の運用どおり方式ごとにブランチを切る。

【比較中の候補】ブランチ `feature/hsv-mask` で、青背景との色の差(HSV)で部品のマスクを作り、最大の塊に minAreaRect を取る方式を試している。dev に入れるかは未決定。採用が決まって dev にマージされたら、この仕様書の5・6・9・10章を更新すること。

## 11. 未実装の範囲と続きの作り方

### 11.1 トリミング
- 【推測】回転後の画像で部品の外接長方形を求め、余白を付けて切り出す。回転時に使った minAreaRect を回転後の座標に変換して使えば再検出が不要。
- 未確定: 余白の量、縦横比を固定するか(`docs/requirements.md` 7.2)。
- 置き場所: `process/` に関数(例 `crop.py`)、呼び出しは `CorrectionService` に追加。debug PNG の番号は続き(`07_...`)にする。

### 11.2 リサイズ
- 【推測】レポートの1枠に合わせた固定サイズにする。縦横比を保って余白を足すか、切り出し時に比率をそろえる。
- 未確定: 出力サイズ・形式。設定値は `ProcessConfig`(または新しい dataclass)に置く。

### 11.3 pptx レポート
- 【資料】部品11点 × 2方向を、部品名ラベル付きで格子状に並べた「外観まとめ」スライド(`docs/requirements.md` 6章)。
- 【推測】`service/report_service.py` を作り、実際の pptx 生成は新しい層(例 `app/report/`)か `process` とは別のモジュールに置く。main.py からはサービスだけを呼ぶ。
- 未確定: python-pptx が社内で許可済みか。許可が無い場合は標準ライブラリ(zipfile + XML)で作る必要がある。外部ライブラリを足すときは `requirements.txt` に理由をコメントで書く(CLAUDE.md)。
- 未確定: 部品名リスト、撮影した画像と部品名・方向の対応付けの方法(撮影時に入力するか、撮影順で決めるか)。

## 12. 変更するときの注意

- git 運用は `CLAUDE.md` に従う(`dev` が作業ブランチ、新機能・方式比較・リファクタはブランチを切ってまず `dev` にマージ、`main` と push はユーザーの指示があるときだけ)。
- 処理を変えたら `tools/eval_angle.py` で level_1・level_2 の画像の誤差を比べ、結果をコミットメッセージや docs に残す。
- 実装を変えたらこの仕様書も更新する(特に 1章の表、5〜7章、10章)。
