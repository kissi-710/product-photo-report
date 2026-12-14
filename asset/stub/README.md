# asset/stub

スタブカメラ用の画像。難易度ごとにフォルダを分けている(スタブカメラはサブフォルダを読まないので、`--stub asset/stub/level_N` のようにフォルダを指定する)。

- `level_0/sample_tilt_*.png`(tools/make_sample.py で作成): 実写よりずっときれいな合成画像4枚。
  **動作確認用。精度評価には使わない**(2026-12-14、debug を見たユーザーの判断: 実写はこんなにきれいにならない)。自動テスト(tests/)でも使う。
- `level_1/`(tools/make_difficult_sample.py で作成): 反射・白飛び・ボケ・影・映り込み・ホコリを入れた難しい合成画像14枚と正解 `ground_truth.csv`。
- `level_2/`(tools/make_level2_sample.py で作成): さらに難しい合成画像17枚(青の映り込み・画像の端で切れる・撮影ボックスの壁・照明ムラ・青白い反射など)と正解 `ground_truth.csv`(中心座標つき)。

方式の評価は level_1・level_2 を使う(tools/eval_angle.py, tools/compare_methods.py)。ただしこれも合成画像なので、最終判断は実写で行う。
