import numpy as np
import pytest
import torch

from dataset import generate_aerial_scene, rgb_to_traversability
from graph_planning import TraversabilityGraph, dijkstra_shortest_path
from models import PathSCConfig, SemComTransceiver
from train_and_evaluate import transmit_global_map
from validate_research import matched_uniform
from wireless_channel import pass_through_wireless_channel


def test_shortest_path_and_invalid_endpoint():
    graph = TraversabilityGraph(np.ones((4, 4)), grid_size=4)
    path, weight = dijkstra_shortest_path(graph, (0, 0), (3, 3))
    assert path == [(0, 0), (1, 1), (2, 2), (3, 3)]
    assert weight == pytest.approx(6 * np.sqrt(2))
    assert weight == graph.path_total_weight(path)
    with pytest.raises(ValueError, match='outside'):
        dijkstra_shortest_path(graph, (-1, 0), (3, 3))
    with pytest.raises(ValueError, match='divide'):
        TraversabilityGraph(np.ones((5, 5)), grid_size=4)


@pytest.mark.parametrize('channel', ('AWGN', 'Rayleigh'))
def test_channel_local_random_stream_and_active_snr(channel):
    signal = torch.ones(1, 2, 32768)
    signal[:, 1] = 0
    mask = torch.tensor([[[1.0], [0.0]]])
    global_rng = torch.random.get_rng_state()

    def receive():
        return pass_through_wireless_channel(signal, 12, channel, generator=torch.Generator().manual_seed(9), active_mask=mask)

    received = receive()
    assert torch.isfinite(received).all() and torch.equal(received, receive())
    assert torch.equal(global_rng, torch.random.get_rng_state())
    if channel == 'AWGN':
        noise_power = (received[:, 0] - 1).square().mean().item()
        assert -10 * np.log10(noise_power) == pytest.approx(12, abs=0.15)


def test_receiver_only_matches_decoder_and_payload_assumption():
    cpu = torch.device('cpu')
    cfg = PathSCConfig(img_size=16, embed_dim=32, encoder_depth=2, decoder_depth=1)
    model = SemComTransceiver(cfg, mode='mae_sc').eval()
    rgb = np.full((3, 16, 16), .5, dtype=np.float32)
    masks = []
    rng_before = torch.random.get_rng_state()
    reconstructed, bits, _ = transmit_global_map(rgb, 'MAE-SC', {'MAE-SC': model}, cpu,
                                                  grid_n=1, seed=17, receiver_only=True, token_masks=masks)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    with torch.no_grad():
        direct = model(torch.from_numpy(rgb)[None], active_token_power=True,
                       channel_generator=torch.Generator().manual_seed(17),
                       mask_generator=torch.Generator().manual_seed(18))
    np.testing.assert_array_equal(reconstructed, direct['x_hat'][0].numpy())
    np.testing.assert_array_equal(masks[0].ravel(), direct['final_mask'][0].numpy())
    assert bits == 32 * cfg.embed_dim + 4  # 1 retained token and 4 mask bits


def test_uniform_allocator_matches_rounded_total():
    adaptive = [.25, .31, .52, .91]
    uniform = matched_uniform(adaptive, 64, 7)
    counts = [round(d * 64) for d in uniform]
    assert sum(counts) == sum(round(d * 64) for d in adaptive)
    assert max(counts) - min(counts) <= 1
    assert uniform == matched_uniform(adaptive, 64, 7)


def test_color_mapping_is_finite_for_synthetic_scenes():
    with np.errstate(over='raise', divide='raise', invalid='raise'):
        rgb, _, tau = generate_aerial_scene(128, 'urban', 4)
        np.testing.assert_array_equal(rgb_to_traversability(rgb), tau)
    assert np.isfinite(tau).all() and np.all((0.02 <= tau) & (tau <= 1))
