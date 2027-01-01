#!/usr/bin/env python3
# Copyright (c) 2026 oatsu
"""
NNSVSモデルのうちf0の生成に必要な部分だけをONNXに変換する。(開発者用)

- timelag_model.pth  → timelag_model.onnx
- duration_model.pth → duration_model.onnx
- acoustic_model.pth → lf0_model.onnx (lf0_model のみ)

必要なもの: PyTorch, NNSVS (https://github.com/oatsu-gh/nnsvs) など。requirements_convert.txt を参照。
NNSVSは nnsvs-master フォルダに置くか、pipでインストールしておく。

使い方:
    python convert_model_to_onnx.py [モデルのフォルダ]
"""
import sys
import warnings
from argparse import ArgumentParser
from glob import glob
from importlib import import_module
from os.path import abspath, dirname, exists, isdir, join

import numpy as np
import onnx
import torch
import yaml
from onnx import TensorProto, helper, numpy_helper

sys.path.append(join(dirname(abspath(__file__)), 'nnsvs-master'))

OPSET = 17


def build_model(net_config: dict, state_dict: dict):
    """netGの設定からモデルを作って重みを読み込む。"""
    net_config = dict(net_config)
    module, name = net_config.pop('_target_').rsplit('.', 1)
    model = getattr(import_module(module), name)(**net_config)
    model.load_state_dict(state_dict)
    return model.eval()


def load_checkpoint(model_dir, name):
    """設定と重みを読み込む。"""
    with open(join(model_dir, f'{name}_model.yaml'), encoding='utf-8') as f:
        config = yaml.safe_load(f)
    # 日本語を含むパスでも読めるようにファイルオブジェクトを渡す
    with open(join(model_dir, f'{name}_model.pth'), 'rb') as f:
        # NOTE: 信頼できるモデルだけを変換すること
        checkpoint = torch.load(f, map_location='cpu', weights_only=False)
    return config, checkpoint['state_dict']


class PhonemeLevelWrapper(torch.nn.Module):
    """timelag, duration モデルの推論部分"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        """混合密度ネットワークのときは、最も重い分布の (平均, 標準偏差) を返す。"""
        out = self.model(x, [x.shape[1]])
        if not isinstance(out, tuple):
            return out
        # NOTE: NNSVSの実装は音素数が固定されたONNXになってしまうので、ここで選び直す
        log_pi, log_sigma, mu = out  # (B, T, G) or (B, T, G, D), (B, T, G, D), (B, T, G, D)
        idx = torch.argmax(log_pi, dim=2, keepdim=True)
        if log_pi.dim() == 3:
            idx = idx.unsqueeze(-1).repeat(1, 1, 1, mu.shape[-1])
        return (torch.gather(mu, 2, idx).squeeze(2),
                torch.exp(torch.gather(log_sigma, 2, idx)).squeeze(2))


class EncoderWrapper(torch.nn.Module):
    """BiLSTMResF0NonAttentiveDecoder の自己回帰でない部分"""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        """自己回帰デコーダの入力 (steps, 1, C) と、楽譜の音高 (steps, 1, r) を返す。"""
        m = self.model
        lf0_score = x[:, :, m.in_lf0_idx].unsqueeze(-1)
        out = torch.cat([m.ff(x), lf0_score], dim=-1)
        out = m.conv(out.transpose(1, 2)).transpose(1, 2)
        out, _ = m.lstm(out)
        out = torch.cat([out, lf0_score], dim=-1)
        r = m.reduction_factor
        if m.decoder.conv_downsample is not None:
            out = m.decoder.conv_downsample(
                out.transpose(1, 2)).transpose(1, 2)
        else:
            out = out[:, r - 1::r]
        lf0_score = lf0_score * (m.in_lf0_max - m.in_lf0_min) + m.in_lf0_min
        return out.transpose(0, 1), lf0_score.reshape(-1, 1, r)


def export(module, path, x, **kwargs):
    """PyTorchのモデルをONNXに変換する。"""
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        torch.onnx.export(
            module, (x,), path, input_names=['x'], opset_version=OPSET,
            dynamo=False, **kwargs)
    onnx.checker.check_model(onnx.load(path))


def make_decoder_graph(model):
    """自己回帰デコーダをONNXのScanで組み立てる。"""
    decoder = model.decoder
    residual_scale = 600 * np.log(2) / 1200
    initializers, nodes = [], []

    def const(name, value):
        value = np.asarray(value)
        if value.dtype == np.float64:
            value = value.astype(np.float32)
        initializers.append(numpy_helper.from_array(value, name))
        return name

    def node(op, inputs, outputs, **attrs):
        outputs = [outputs] if isinstance(outputs, str) else outputs
        nodes.append(helper.make_node(op, inputs, outputs, **attrs))
        return outputs[0]

    hidden = decoder.lstm[0].hidden_size
    n_layers = len(decoder.lstm)
    r = model.reduction_factor

    x = node('Concat', ['enc', node('Mul', ['prev', 'mask'], 'prev_dropped')],
             'lstm_in', axis=1)
    for i, layer in enumerate(decoder.lstm):
        cell = layer.cell
        weights = {k: v.detach().numpy() for k, v in cell.named_parameters()}
        gates = node('Add', [
            node('Gemm', [x, const(f'w_ih{i}', weights['weight_ih']),
                          const(f'b_ih{i}', weights['bias_ih'])], f'g_ih{i}', transB=1),
            node('Gemm', [f'h{i}', const(f'w_hh{i}', weights['weight_hh']),
                          const(f'b_hh{i}', weights['bias_hh'])], f'g_hh{i}', transB=1)
        ], f'gates{i}')
        # PyTorchのLSTMCellの重みは i, f, g, o の順に並んでいる
        node('Split', [gates], [f'{g}{i}_raw' for g in 'ifgo'], axis=1, num_outputs=4) \
            if OPSET >= 18 else \
            node('Split', [gates], [f'{g}{i}_raw' for g in 'ifgo'], axis=1)
        node('Sigmoid', [f'i{i}_raw'], f'i{i}')
        node('Sigmoid', [f'f{i}_raw'], f'f{i}')
        node('Tanh', [f'g{i}_raw'], f'g{i}')
        node('Sigmoid', [f'o{i}_raw'], f'o{i}')
        c = node('Add', [node('Mul', [f'f{i}', f'c{i}'], f'fc{i}'),
                         node('Mul', [f'i{i}', f'g{i}'], f'ig{i}')], f'c_new{i}')
        h = node('Mul', [f'o{i}', node('Tanh', [c], f'tc{i}')], f'h_new{i}')
        if layer.zoneout > 0:
            old, new = const(f'z_old{i}', np.float32(layer.zoneout)), \
                const(f'z_new{i}', np.float32(1 - layer.zoneout))
            h = node('Add', [node('Mul', [old, f'h{i}'], f'zh_o{i}'),
                             node('Mul', [new, h], f'zh_n{i}')], f'h_out{i}')
            c = node('Add', [node('Mul', [old, f'c{i}'], f'zc_o{i}'),
                             node('Mul', [new, c], f'zc_n{i}')], f'c_out{i}')
        else:
            h = node('Identity', [h], f'h_out{i}')
            c = node('Identity', [c], f'c_out{i}')
        x = h
    out = node('MatMul', [
        node('Concat', [x, 'enc'], 'hcs', axis=1),
        const('w_out', decoder.feat_out.weight.detach().numpy().T)], 'out')
    if decoder.scaled_tanh:
        out = node('Mul', [node('Tanh', [out], 'out_tanh'),
                           const('res_scale', np.float32(residual_scale))], 'residual')
    out = node('Div', [
        node('Sub', [node('Add', [out, 'score'], 'lf0_denorm'),
                     const('lf0_mean', np.float32(model.out_lf0_mean))], 'lf0_centered'),
        const('lf0_scale', np.float32(model.out_lf0_scale))], 'lf0_norm')
    node('Slice', [out, const('s0', np.array([r - 1])), const('s1', np.array([r])),
                   const('s2', np.array([1]))], 'prev_new')

    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    states_in = [s for i in range(n_layers) for s in (f'h{i}', f'c{i}')]
    states_out = [s for i in range(n_layers) for s in (f'h_out{i}', f'c_out{i}')]
    enc_dim = decoder.feat_out.in_features - hidden
    body = helper.make_graph(
        nodes, 'decoder_step',
        [info(s, [1, hidden]) for s in states_in] +
        [info('prev', [1, 1]), info('enc', [1, enc_dim]),
         info('score', [1, r]), info('mask', [1, 1])],
        [info(s, [1, hidden]) for s in states_out] +
        [info('prev_new', [1, 1]), info('lf0_norm', [1, r])],
        initializers)
    zeros = [
        numpy_helper.from_array(np.zeros((1, hidden), np.float32), 'state_zero'),
        numpy_helper.from_array(np.zeros((1, 1), np.float32), 'prev_zero')]
    scan = helper.make_node(
        'Scan',
        ['state_zero'] * len(states_in) +
        ['prev_zero', 'enc_seq', 'score_seq', 'dropout_mask'],
        [f'last_{s}' for s in states_in] + ['last_prev', 'lf0'],
        body=body, num_scan_inputs=3)
    return [scan], zeros


def export_lf0_model(config, state_dict, path):
    """acousticモデルからlf0_modelだけを取り出してONNXに変換する。"""
    net = config['netG']
    if 'lf0_model' not in net:
        raise ValueError('lf0_model が分離されていないacousticモデルには対応していません。')
    if any(config['has_dynamic_features']):
        raise ValueError('動的特徴量を使うacousticモデルには対応していません。')
    lf0_config = dict(net['lf0_model'])
    # 親モデルが推論時に渡す値
    for key in ('in_lf0_min', 'in_lf0_max', 'out_lf0_mean', 'out_lf0_scale'):
        lf0_config[key] = net[key]
    if not lf0_config['_target_'].endswith('.BiLSTMResF0NonAttentiveDecoder') \
            or lf0_config.get('use_mdn') or lf0_config.get('embed_dim') is not None \
            or lf0_config.get('prenet_layers', 2) > 0:
        raise ValueError(f'未対応の lf0_model です。: {lf0_config}')

    prefix = 'lf0_model.'
    model = build_model(lf0_config, {
        k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)})

    r = model.reduction_factor
    export(EncoderWrapper(model), path, torch.rand(1, r * 25, lf0_config['in_dim']),
           output_names=['enc_seq', 'score_seq'],
           dynamic_axes={'x': {1: 'frames'}, 'enc_seq': {0: 'steps'},
                         'score_seq': {0: 'steps'}})

    onnx_model = onnx.load(path)
    graph = onnx_model.graph
    nodes, initializers = make_decoder_graph(model)
    graph.node.extend(nodes)
    graph.initializer.extend(initializers)
    graph.input.append(helper.make_tensor_value_info(
        'dropout_mask', TensorProto.FLOAT, ['steps', 1, 1]))
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info(
        'lf0', TensorProto.FLOAT, ['steps', 1, r]))
    helper.set_model_props(onnx_model, {
        'reduction_factor': str(r),
        'dropout': str(model.decoder.prenet_dropout),
        'out_lf0_idx': str(net['out_lf0_idx'])})
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, path)
    return model


def convert(model_dir):
    """フォルダ内のモデルを変換する。"""
    for name in ('timelag', 'duration'):
        config, state_dict = load_checkpoint(model_dir, name)
        if any(config['has_dynamic_features']):
            raise ValueError(f'動的特徴量を使う{name}モデルには対応していません。')
        model = build_model(config['netG'], state_dict)
        path = join(model_dir, f'{name}_model.onnx')
        outputs = ['mu', 'sigma'] if model.prediction_type().name == 'PROBABILISTIC' else ['y']
        export(PhonemeLevelWrapper(model), path, torch.rand(1, 20, config['netG']['in_dim']),
               output_names=outputs,
               dynamic_axes={k: {1: 'length'} for k in ['x'] + outputs})
        print('Saved', path)
    config, state_dict = load_checkpoint(model_dir, 'acoustic')
    path = join(model_dir, 'lf0_model.onnx')
    export_lf0_model(config, state_dict, path)
    print('Saved', path)


def main():
    """モデルのフォルダを探して変換する。"""
    parser = ArgumentParser(description='NNSVSモデルのf0生成に必要な部分をONNXに変換する。')
    parser.add_argument('model_dir', nargs='?',
                        help='config.yaml があるフォルダ (省略時は model フォルダ内のすべて)')
    args = parser.parse_args()
    if args.model_dir is not None:
        model_dirs = [args.model_dir]
    else:
        root = join(dirname(abspath(__file__)), 'model')
        model_dirs = [d for d in sorted(glob(join(root, '*')) + glob(join(root, '*', 'model')))
                      if isdir(d) and exists(join(d, 'acoustic_model.pth'))]
    if len(model_dirs) == 0:
        sys.exit('変換するモデルが見つかりません。')
    for model_dir in model_dirs:
        print('Converting', model_dir)
        convert(abspath(model_dir))


if __name__ == '__main__':
    main()
