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
- 同梱の python を 3.14 に更新
  - f0 以外 (mgc, bap, vuv, ボコーダー) の推論を省いた
  - PyTorch と NNSVS が不要になり、初回起動時の PyTorch のインストールもなくなった
- レンダリングに失敗する不具合を修正
  - 最新の PyTorch では起動できない
  - 「かっ」のように複数の音を含む歌詞、「ー」「+」などの変換テーブルにない歌詞、休符だけの選択、1ノートだけの選択
  - UTAU がレジストリに登録されていない環境
- スタイル選択画面でスタイルシフトの選択が反映されない不具合を修正
- スタイルの指定がピッチに反映されない不具合を修正 (flag_separator_for_enupitch.py)
- ピッチがノート位置からずれる不具合を修正
  - 短いノートで時刻の丸め誤差が累積する
  - 途中の休符でテンポを変更しているとき、それ以降がずれる
- ピッチ点を間引くとき、極値に加えて変曲点も残し、ピッチ曲線の形状 (PBM) を元の f0 に合わせて選ぶようにした
- ピッチ点の音高を四分音 (50cent) 単位に丸めるようにした
  - 単位は `extensions/f0_feedbacker.py` の `PBY_UNIT_CENT` で変更できます。
- f0が前のノートの音高を最後に横切るところから、次のノートのピッチを書き始めるようにした
- 前後の点を結ぶ直線の近くにあるピッチ点を省くようにした (`THINNING_RATIO`)
- ピッチ点の決め方を、実行時の画面で2種類から選べるようにした
  - Fitting (再現度優先): 点の時刻・高さ、曲線の形状、ビブラートを、元の f0 との誤差が小さくなるように計算で合わせます。
  - Rule-based (速度優先): 元の f0 との比較をせず、決まった手順だけで決めます。
  - 画面を使わないときは `extensions/f0_feedbacker.py` の `DEFAULT_MODE` (初期値は Fitting) に従います。
  - ノートの高さや長さをあとから変えても、継ぎ目がなめらかにつながります。
- f0 のビブラート (ノートの終わり側にある周期的な揺れ) を、ピッチ点ではなく UTAU のビブラート (VBR) で再現するようにした
  - ノートの前半の揺れや、周期のそろわない揺れは、ピッチ点で表します。
  - Fitting では、ノートの終わりまで続かない揺れなど、VBR では元の f0 から遠ざかるものは、これまでどおりピッチ点で表します。
  - ビブラートのないノートでは、もとのビブラートを消します。
  - しきい値は `extensions/f0_feedbacker.py` の `VIBRATO_` で始まる定数で変更できます。

## 開発者用のメモ

### 開発環境

[uv](https://docs.astral.sh/uv/) を使います。Python は 3.14 です。(3.15 は onnxruntime が未対応)

- `uv sync` … 開発用の環境を作る
- `uv run pytest` … テストを実行する
- `uv run enupitch.py (UTAUプラグイン用の一時ファイル)` … プラグインを実行する

依存パッケージを更新するときは `uv lock --upgrade` を実行して、`uv.lock` をコミットしてください。

### モデルの ONNX への変換

EnuPitch の実行には、NNSVS のモデルを変換した `timelag_model.onnx`, `duration_model.onnx`, `lf0_model.onnx` が必要です。

1. https://github.com/oatsu-gh/nnsvs をダウンロードして `nnsvs-master` フォルダに置く。
2. `python -m pip install -r requirements_convert.txt`
3. `python convert_model_to_onnx.py model/(モデルのフォルダ)`

変換には PyTorch が必要なので、開発用の環境とは別の Python を使ってください。

### 配布用 zip の作成

`uv run --no-project prepare_enupitch_release.py` を実行すると `_release` フォルダに zip ができます。

- python.org の embeddable Python を取得し、SHA256 を照合します。
- `uv.lock` のとおりのパッケージを、ハッシュを照合しながら入れます。
- 利用者のPCでは何もダウンロードしません。

### GitHub Actions

`.github/workflows/build.yml` が、push のたびに次のことをします。

1. テスト (Windows と Linux)
2. モデルの ONNX への変換 (v0.2.0 のリリースに含まれるモデルを使用。結果はキャッシュされます)
3. 配布用 zip の作成と、Windows での動作確認
4. zip をワークフローの成果物 (Artifacts) として保存

### リリースの手順

1. `pyproject.toml` と `enupitch.py` のバージョン、`RELEASE_NOTES.md` を書き換えて、main にマージする。
2. `v0.3.0` のようなタグを push する。
3. GitHub Actions が zip を作り、そのタグのリリースに添付する。リリースがなければ、`RELEASE_NOTES.md` の内容で下書きを作る。
4. リリースの内容を確認して公開する。

## 連絡先

CrazY ( https://twitter.com/crazy_toho )
