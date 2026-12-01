"""Evaluation utilities: 1:1 EER and the Knowledge Relay decision rule.

Two protocols are reported, mirroring ``src/main/trainerDDP_multistage.py``:

* **1:1 EER** — every pair of the csv is scored with the physiological feature,
  distances are ``1 - cosine`` and the EER is the crossing point of FAR / FRR;
* **KR EER** (``topK_beh`` in the research code) — Stage I ranks the gallery by
  physiological distance and keeps the Top-K candidates, Stage II picks the
  candidate with the smallest behavioural distance; the EER is computed on those
  selected pairs and the genuine/impostor label comes from the identity field of
  the video name.
"""

import csv

import numpy as np


def _stack(features):
    features = np.asarray(features, dtype=np.float32)
    norm = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norm, 1e-12, None)


def _video_id(name, position=2):
    """Identity field of a video name: ``1_1_005_2_0`` -> ``005``."""
    parts = str(name).split('_')
    return parts[position] if len(parts) > position else str(name)


def cosine_distance(features1, features2):
    features1 = _stack(features1)
    features2 = _stack(features2)
    return 1.0 - np.sum(features1 * features2, axis=1)


def compute_eer(genuine_distances, impostor_distances, num_thresholds=1000):
    """Equal error rate of a distance score (lower = more similar)."""
    genuine = np.asarray(genuine_distances, dtype=np.float64)
    impostor = np.asarray(impostor_distances, dtype=np.float64)
    if genuine.size == 0 or impostor.size == 0:
        raise ValueError('EER needs both genuine and impostor pairs')

    thresholds = np.linspace(min(genuine.min(), impostor.min()),
                             max(genuine.max(), impostor.max()), num_thresholds)
    # genuine is accepted when distance < threshold, impostor likewise
    frr = np.mean(genuine[None, :] >= thresholds[:, None], axis=1)
    far = np.mean(impostor[None, :] < thresholds[:, None], axis=1)
    index = int(np.argmin(np.abs(far - frr)))
    return float((far[index] + frr[index]) / 2.0), float(thresholds[index])


def read_pairs(csv_path):
    """``(video_1, video_2)`` rows of a test csv, header skipped."""
    pairs = []
    with open(csv_path) as handle:
        for i, row in enumerate(csv.reader(handle)):
            if i == 0 or len(row) < 2:
                continue
            pairs.append((row[0], row[1]))
    if not pairs:
        raise ValueError(f'no pairs in {csv_path}')
    return pairs


def evaluate_pairs(csv_path, name_to_feature):
    """1:1 verification EER. Returns ``(eer, threshold, (num_genuine, num_impostor))``."""
    genuine, impostor = [], []
    with open(csv_path) as handle:
        for i, row in enumerate(csv.reader(handle)):
            if i == 0 or len(row) < 3:
                continue
            distance = cosine_distance(name_to_feature[row[0]][None],
                                       name_to_feature[row[1]][None])[0]
            (genuine if row[2] == '1' else impostor).append(distance)

    eer, threshold = compute_eer(genuine, impostor)
    return eer, threshold, (len(genuine), len(impostor))


def kr_evaluate(csv_path, phy_by_name, beh_by_name, top_k=10,
                id_position=2, chunk=2048):
    """Knowledge-Relay EER: physiological Top-K pruning + behavioural selection.

    Returns ``(eer, threshold, stats)``.
    """
    pairs = read_pairs(csv_path)
    probes = list(dict.fromkeys(video_1 for video_1, _ in pairs))
    gallery = list(dict.fromkeys(video_2 for _, video_2 in pairs))
    probe_index = {name: i for i, name in enumerate(probes)}

    phy_probe = _stack([phy_by_name[name] for name in probes])
    phy_gallery = _stack([phy_by_name[name] for name in gallery])
    beh_probe = _stack([beh_by_name[name] for name in probes])
    beh_gallery = _stack([beh_by_name[name] for name in gallery])

    # ---- Stage I: physiological coarse filtering ----
    distance_phy = 1.0 - phy_probe @ phy_gallery.T          # probes x gallery
    k = min(top_k, len(gallery))
    candidates = np.argsort(distance_phy, axis=1)[:, :k]     # probes x K

    # ---- Stage II: behavioural fine identification ----
    rows = np.asarray([probe_index[video_1] for video_1, _ in pairs])
    candidate_rows = candidates[rows]                        # pairs x K
    chosen = np.empty(len(pairs), dtype=np.int64)
    scores = np.empty(len(pairs), dtype=np.float32)
    for start in range(0, len(pairs), chunk):
        block = slice(start, start + chunk)
        similarity = np.einsum('nd,nkd->nk',
                               beh_probe[rows[block]], beh_gallery[candidate_rows[block]])
        best = similarity.argmax(axis=1)
        chosen[block] = candidate_rows[block][np.arange(len(best)), best]
        scores[block] = similarity[np.arange(len(best)), best]

    distances = 1.0 - scores
    genuine = np.asarray([
        _video_id(pairs[i][0], id_position) == _video_id(gallery[chosen[i]], id_position)
        for i in range(len(pairs))
    ])
    stats = {'pairs': len(pairs), 'genuine': int(genuine.sum()),
             'impostor': int((~genuine).sum())}
    if genuine.all() or not genuine.any():
        return float('nan'), float('nan'), stats

    eer, threshold = compute_eer(distances[genuine], distances[~genuine])
    return eer, threshold, stats
