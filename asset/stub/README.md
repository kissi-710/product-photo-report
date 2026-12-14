# asset/stub

スタブカメラ用の画像。

- 直下の `sample_tilt_*.png`(tools/make_sample.py で作成): 実写よりずっときれいな合成画像。
  **動作確認用。精度評価には使わない**(2026-12-14、debug を見たユーザーの判断: 実写はこんなにきれいにならない)。
- `difficult/`(tools/make_difficult_sample.py で作成): 反射・白飛び・ボケ・影・映り込み・ホコリを入れた難しい合成画像14枚と正解 `ground_truth.csv`。
  方式の評価はこちらを使う(tools/eval_angle.py, tools/compare_methods.py)。ただしこれも合成画像なので、最終判断は実写で行う。
