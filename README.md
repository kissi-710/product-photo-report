# product-photo-report

製品(部品)を USB カメラで撮影し、画像の自動補正と pptx レポートの自動作成を練習する実習。

## 現在の実装範囲

撮影 → 回転補正まで(トリミング・リサイズ・pptx 作成は未実装)。

1. 撮影: カメラ映像をウィンドウに表示し続け、スペースキーで撮影。指定回数撮影したら加工へ。ESC で中断。
2. 加工: 各段階を `export/<日時>/debug/` に PNG で保存する。
   - `00_original` 元画像
   - `01_gray` グレースケール
   - `02_blur` ガウスぼかし(**無効化中** `ProcessConfig.use_gaussian_blur = False`)
   - `03_canny` Canny でエッジ取得(2値)
   - `04_closing` エッジ画像にクロージング(途切れたエッジをつなぐ)
   - 輪郭抽出は**無効化中**(`ProcessConfig.use_contours = False`)。代わりに全エッジ点を使う
   - `05_minarearect` 全エッジを覆う最小の長方形(minAreaRect)を赤で描画
   - `06_rotated` 長辺が水平になるよう回転
   - 回転後の画像は `export/<日時>/<名前>_rotated.png` にも保存
3. 部品の探し方は `ProcessConfig.method`(または `--method`)で切り替える。上の 01〜04 は `canny`(既定・従来方式)のもの。
   `hsv`(色で切り出す方式、比較検証中)の途中画像は次のとおり。
   - `01_blur` カラーのままガウスぼかし(`hsv_use_blur`)
   - `02_notblue` HSV で背景の青ではない部分を 255 にしたマスク
   - `03_morph` オープニング(点ノイズ除去)→クロージング(穴埋め)
   - `04_largest` いちばん大きい塊だけを残す(ホコリ等を無視)
   - `05_minarearect` / `06_rotated` は canny と同じ

## フォルダ構成

```
app/
  main.py            CLI の入口。service だけを呼ぶ(ウィンドウ表示・キー入力もここ)
  config/            設定(撮影回数、カメラ番号、画像処理のパラメータ、出力先)
  service/           サービス層。main.py や将来の GUI(route など)から呼ばれる中継
                     hardware / process を直接触らせない。画面や入力方法に依存しない
  hardware/camera/   interface.py(抽象)/ real.py(VideoCapture)/ stub.py(画像フォルダ)
  process/           画像処理(preprocess.py: グレー・ぼかし・Canny・クロージング、
                     rotation.py: minAreaRect・角度・回転)
  utils/             画像の読み書き(日本語パス対策)
asset/stub/          スタブカメラ用の画像(難易度別)
  level_0/           簡単なサンプル4枚(動作確認用)
  level_1/           難しい合成画像14枚+正解 ground_truth.csv
  level_2/           もっと難しい合成画像17枚+正解 ground_truth.csv
export/              出力先(実行ごとに <日時>/ を作る。git 管理外)
tools/make_sample.py スタブ用のサンプル画像(青背景の合成画像)を asset/stub/level_0/ に作る
tools/make_difficult_sample.py  level_1 の画像を作る
tools/make_level2_sample.py     level_2 の画像を作る
tools/eval_angle.py  正解との角度誤差を測る(既定 level_1。フォルダ指定で level_2 も)
```

## セットアップ(Windows)

```bat
setup.bat
```

作業フォルダ内に `.venv` を作り、`requirements.txt`(OpenCV)を入れる。

## 実行(作業フォルダで)

```bat
rem 実機カメラで撮影して加工(カメラ0番、2枚)
.venv\Scripts\python -m app.main --camera 0 --shots 2

rem カメラ無しで確認する
.venv\Scripts\python -m app.main --stub --shots 2                (asset/stub/level_0 の画像をスタブカメラとして撮影。--stub asset/stub/level_2 なども可)
.venv\Scripts\python -m app.main --images asset\stub\level_1\*.png (画像を直接加工)
.venv\Scripts\python tools\make_sample.py                         (サンプル画像を作り直す)

rem 方式の評価(難しい画像14枚)
.venv\Scripts\python -m app.main --images asset\stub\*.png --method hsv   (色で切り出す方式で加工)
.venv\Scripts\python tools\eval_angle.py --method hsv                     (角度誤差と中心のずれを表で出す)
.venv\Scripts\python tools\compare_methods.py                             (3方式(今のフロー・ぼかし有効・HSV)を並べた HTML を export\compare\<日時>\index.html に出す)
```

## 外部ライブラリ

- OpenCV(`opencv-python`): カメラ取得と画像処理を標準ライブラリだけで実装するのは現実的でないため使用。numpy は OpenCV の依存として入る。
