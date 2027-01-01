"""
nnmnkwii 0.1.3 (https://github.com/r9y9/nnmnkwii) のうち、EnuPitch が使う部分だけを取り出したもの。

nnmnkwii は C 拡張を含むので、新しい Python 向けにはコンパイルが必要になる。
ここにあるモジュールは Python だけで書かれているので、そのまま同梱できる。

- hts.py: nnmnkwii/io/hts.py (変更なし)
- merlin.py: nnmnkwii/frontend/merlin.py (import 文のみ変更)
- note_mapping.py: nnmnkwii/frontend/__init__.py
- f0.py: nnmnkwii/preprocessing/f0.py (変更なし)

ライセンスは同じフォルダの LICENSE.md を参照。
"""
