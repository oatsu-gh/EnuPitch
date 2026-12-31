# EnuPitch

ピッチを自動生成するUTAUプラグイン

## 使い方

1. ノートを範囲選択してプラグインを起動してください。

## 利用規約

同梱の LICENSE ファイルをご覧ください。

## 更新履歴

### v0.0.1

- 配布開始
- 配布動画： https://www.nicovideo.jp/watch/sm40920519

### v0.1.0

- 休符前でピッチが下がるのを直す機能を追加

### v0.2.0

- 使用モデルを「波音リツ CRISSCROSS #4230 5style world-diffusion HN-uSFGAN BEAT」に変更
  - flag_separator.py を改造し、モデルのフォルダに flag_separator_for_enupitch.py を配置しています。
- 歌唱スタイル指定用の拡張機能 enupitch_launcher_with_flet.py を追加
- ほか、複数の拡張機能を追加
- 同梱の python を 3.12.7 に更新
- pytorch のインストールに light-the-torch を使うようにした

### v0.2.1

- 同梱モデルの拡張機能 beat_applier の一部パラメータが常に 4/4 になる不具合を (カノンさんが) 修正

### v0.3.0

- 推論を ONNX Runtime で行うようにした
  - f0 以外 (mgc, bap, vuv, ボコーダー) の推論を省いた
  - PyTorch と NNSVS が不要になり、初回起動時の PyTorch のインストールもなくなった
- レンダリングに失敗する不具合を修正
  - 最新の PyTorch では起動できない
  - 「かっ」のように複数の音を含む歌詞、「ー」「+」などの変換テーブルにない歌詞、休符だけの選択、1ノートだけの選択
  - UTAU がレジストリに登録されていない環境
- ピッチがノート位置からずれる不具合を修正
  - 短いノートで時刻の丸め誤差が累積する
  - 途中の休符でテンポを変更しているとき、それ以降がずれる
- ピッチ点を間引くとき、極値に加えて変曲点も残し、ピッチ曲線の形状 (PBM) を元の f0 に合わせて選ぶようにした
- ピッチ点の音高を四分音 (50cent) 単位に丸めるようにした
  - 単位は `extensions/f0_feedbacker.py` の `PBY_UNIT_CENT` で変更できます。
- 前のノートの音高が安定したところから次のノートのピッチを書き始めるようにした
  - ノートの高さや長さをあとから変えても、継ぎ目がなめらかにつながります。

## 開発者用のメモ

### モデルの ONNX への変換

EnuPitch の実行には、NNSVS のモデルを変換した `timelag_model.onnx`, `duration_model.onnx`, `lf0_model.onnx` が必要です。

1. https://github.com/oatsu-gh/nnsvs をダウンロードして `nnsvs-master` フォルダに置く。
2. `python -m pip install -r requirements_convert.txt`
3. `python convert_model_to_onnx.py model/(モデルのフォルダ)`

変換に使う Python は、配布用の python-embed とは別のものを使ってください。

### python-3.12.7-embed-amd64 での環境構築手順

- pysptk (nnmnkwii が使用) をインストールするときに dll とか h ファイルとかが必要なので、インストール版の Python からコピーする。(2024/10/14)
  - python/include/  → python-embeddable/include/
  - python/libs/  → python-embeddable/libs/
- `python ./get-pip.py --no-warn-script-location`
- `python -m pip install -r requirements.txt --no-warn-script-location`

## 連絡先

CrazY ( https://twitter.com/crazy_toho )
