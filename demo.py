"""End-to-end KR-Net demo on synthetic data (no dataset or checkpoint needed).

1. builds KR-Net and reports its size;
2. runs a few training steps and prints every term of Eq. (1);
3. extracts features for a small gallery and a probe;
4. runs the two-stage Knowledge Relay decision of Sec. 3.5.

Weights are randomly initialised, so the scores printed here carry no meaning;
the point is to show the data flow, the shapes and the loss terms.  For a real
run use ``tools/make_toy_dataset.py`` + ``train.py``.

    python demo.py
    python demo.py --size 128 --frames 6 --no-recon
"""

import argparse
import time

import torch

from src.model.krnet import KnowledgeRelay, Model_KRNet
from src.utils.initial import count_parameters, set_random_seed


def synthetic_batch(batch, frames, size, num_classes, seed=0):
    """Moving bright square ("hand") on a dark background + its hand mask."""
    generator = torch.Generator().manual_seed(seed)
    video = torch.zeros(batch, frames, 3, size, size)
    mask = torch.zeros(batch, frames, 1, size, size)
    labels = torch.randint(0, num_classes, (batch,), generator=generator).long()
    hand = max(4, size // 8)
    for b in range(batch):
        cx = size // 2 + int(torch.randint(-size // 6, size // 6 + 1, (1,), generator=generator))
        cy = size // 2 + int(torch.randint(-size // 6, size // 6 + 1, (1,), generator=generator))
        vy = int(torch.randint(-2, 3, (1,), generator=generator))
        for t in range(frames):
            y = min(max(cy + vy * t, 0), size - hand)
            x = min(max(cx, 0), size - hand)
            video[b, t, :, y:y + hand, x:x + hand] = 0.8
            mask[b, t, :, y:y + hand, x:x + hand] = 1.0
    return video, mask, labels


def build_model(args):
    conf = {
        'classes_num': args.classes,
        'feature_dim': 512,
        'image_size': args.size,
        'clip_len': 3,
        'pretrained': args.pretrained,
        'use_mem': not args.no_mem,
        'use_tempconv': not args.no_tempconv,
        'use_attention': not args.no_attention,
    }
    model = Model_KRNet(conf)
    if args.no_recon:
        model.net.decoder = None
    return model


def main():
    parser = argparse.ArgumentParser(description='KR-Net demo')
    parser.add_argument('--frames', type=int, default=12, help='frames per video (T)')
    parser.add_argument('--size', type=int, default=224, help='frame side (224 in the paper)')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--classes', type=int, default=10)
    parser.add_argument('--steps', type=int, default=3, help='training steps to run')
    parser.add_argument('--topk', type=int, default=3, help='K of the KR framework')
    parser.add_argument('--threshold', type=float, default=0.5, help='tau of the KR framework')
    parser.add_argument('--no-mem', action='store_true', help='ablate the MEM')
    parser.add_argument('--no-tempconv', action='store_true', help='ablate the TempConv')
    parser.add_argument('--no-attention', action='store_true', help='ablate channel/spatial attention')
    parser.add_argument('--no-recon', action='store_true', help='skip the reconstruction branch')
    parser.add_argument('--pretrained', action='store_true', help='load ImageNet weights (downloads)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    set_random_seed(args.seed)
    model = build_model(args)

    p_stream = count_parameters(model.net.backbone) + \
        (count_parameters(model.net.mem) if model.net.mem is not None else 0)
    b_stream = count_parameters(model.net.behavior)
    decoder = count_parameters(model.net.decoder) if model.net.decoder is not None else 0
    print(f'model: {p_stream / 1e6:.2f}M (P-stream) + {b_stream / 1e6:.2f}M (B-stream)'
          f' = {(p_stream + b_stream) / 1e6:.2f}M for inference'
          f'   [paper Table 1: 24.82M]')
    if decoder:
        print(f'       + {decoder / 1e6:.2f}M training-only decoder'
              f' = {count_parameters(model) / 1e6:.2f}M total')
    clips = (args.frames + 2) // 3
    print(f'input: batch={args.batch}, frames={args.frames}, size={args.size}x{args.size}'
          f'  ->  LF clips: {clips} of 3x{args.size // 4}x{args.size // 4}')

    video, mask, labels = synthetic_batch(args.batch, args.frames, args.size, args.classes)

    # ---------------- 1) training step: Eq. (1) ----------------
    if not args.no_recon:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        model.train()
        print('\n[1] training steps  (L = L_A + L_C + L_S + 20 L_H)')
        for step in range(args.steps):
            start = time.time()
            out = model({'RGB': video, 'mask': mask}, labels)
            optimizer.zero_grad(set_to_none=True)
            out['loss'].backward()
            optimizer.step()
            losses = {k: float(v) for k, v in out['loss_dict'].items()}
            print(f'  step {step + 1}: total={float(out["loss"]):8.3f}  '
                  + '  '.join(f'{k}={v:.3f}' for k, v in losses.items())
                  + f'   ({time.time() - start:.1f}s)')

    # ---------------- 2) feature extraction ----------------
    model.eval()
    with torch.no_grad():
        start = time.time()
        features = model({'RGB': video})
        print(f'\n[2] features: phy {tuple(features["phy_feature"].shape)}'
              f', beh {tuple(features["beh_feature"].shape)}'
              f'   ({time.time() - start:.1f}s)')

    # ---------------- 3) Knowledge Relay ----------------
    gallery_video, _, _ = synthetic_batch(args.classes, 3, args.size, args.classes, seed=1)
    with torch.no_grad():
        gallery = model({'RGB': gallery_video})
    relay = KnowledgeRelay(top_k=args.topk, threshold=args.threshold).enroll(
        gallery['phy_feature'], gallery['beh_feature'], list(range(args.classes)))

    probe_video, _, _ = synthetic_batch(1, 3, args.size, args.classes, seed=1)
    with torch.no_grad():
        probe = model({'RGB': probe_video})
    decision = relay.identify(probe['phy_feature'][0], probe['beh_feature'][0])
    print(f'\n[3] Knowledge Relay (K={args.topk}, tau={args.threshold}):')
    print(f'    probe -> identity={decision["identity"]}  '
          f'phy_sim={decision["physiological_similarity"]:.3f}  '
          f'beh_sim={decision["behavioural_similarity"]:.3f}  '
          f'accepted={decision["accepted"]}')
    print('    note: weights are random, so the decision itself is meaningless;'
          ' this only exercises the code path.')


if __name__ == '__main__':
    main()
