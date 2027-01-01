"""モデルを使うテスト。model フォルダにONNX変換済みのモデルがないときはスキップする。"""
import os
import sys
from glob import glob
from os.path import abspath, dirname, join

import numpy as np
import pytest

ROOT = dirname(dirname(abspath(__file__)))
sys.path.insert(0, ROOT)

from enulib.f0_engine import F0Engine  # noqa: E402
from enulib.nnmnkwii_lite import hts  # noqa: E402

DATA_DIR = join(ROOT, 'tests', 'data')
MODEL_NAME = 'ENUNU_NamineRitsuCC_#4230_5styles_WD_HN-uSFGAN_BEAT'
SEED = 1234


def predict_sample_f0(model_dir) -> np.ndarray:
    """乱数を固定して、サンプルのラベルからf0を計算する"""
    engine = F0Engine(model_dir, seed=SEED)
    labels = engine.predict_timing(hts.load(join(DATA_DIR, 'sample_score.full')))
    return np.asarray(engine.predict_f0(labels)).ravel()


@pytest.fixture(name='model_dir')
def fixture_model_dir():
    paths = glob(join(ROOT, 'model', MODEL_NAME, 'lf0_model.onnx'))
    if not paths:
        # CIでは、モデルがないのを見逃さないように失敗させる
        assert not os.environ.get('ENUPITCH_REQUIRE_MODEL'), 'ONNXに変換済みのモデルがない'
        pytest.skip('ONNXに変換済みのモデルがない')
    return dirname(paths[0])


def test_f0_matches_reference(model_dir):
    """PyTorchでの推論と一致することを確認済みのONNXモデルで作ったf0と一致すること

    モデルを変換し直したときや、依存パッケージを更新したときに結果が変わらないことを確かめる。
    """
    expected = np.loadtxt(join(DATA_DIR, 'reference_f0.csv'))
    f0 = predict_sample_f0(model_dir)
    assert f0.shape == expected.shape
    assert np.max(np.abs(1200 * np.log2(f0 / expected))) < 0.1  # cent


if __name__ == '__main__':
    # 基準のf0を作り直す: python tests/test_model.py
    np.savetxt(join(DATA_DIR, 'reference_f0.csv'),
               predict_sample_f0(join(ROOT, 'model', MODEL_NAME)), fmt='%.6f')
