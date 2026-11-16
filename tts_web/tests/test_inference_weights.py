"""Inference-only packages must keep every used tensor and load strictly."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_weights import FORMAT, inference_state, load_weights, prune_training_modules


def fixture_model():
    model = nn.Module()
    model.tts = nn.Module()
    tts = model.tts
    tts.discriminator = nn.Linear(2, 2)
    tts.mel_loss = nn.Linear(2, 2)
    tts.generator = nn.Module()
    gen = tts.generator
    for name in ('text_encoder', 'decoder', 'flow', 'posterior_encoder'):
        setattr(gen, name, nn.Linear(2, 2))
    gen.duration_predictor = nn.Module()
    dur = gen.duration_predictor
    for name in ('pre', 'dds', 'proj', 'post_pre', 'post_dds', 'post_proj'):
        setattr(dur, name, nn.Linear(2, 2))
    dur.post_flows = nn.ModuleList([nn.Linear(2, 2)])
    dur.log_flow = nn.Identity()
    dur.flows = nn.ModuleList([nn.Linear(2, 2) for _ in range(9)])
    return model


class InferenceWeightsTests(unittest.TestCase):
    def test_filter_matches_pruned_architecture_and_preserves_exact_tensors(self):
        model = fixture_model()
        original = model.state_dict()
        compact = inference_state(original)
        self.assertLess(len(compact), len(original))
        self.assertTrue(all(k.startswith('tts.generator.') for k in compact))
        self.assertTrue(all(torch.equal(v, original[k]) for k, v in compact.items()))
        prune_training_modules(model)
        self.assertEqual(set(model.state_dict()), set(compact))
        model.load_state_dict(compact, strict=True)
        self.assertEqual(len(model.tts.generator.duration_predictor.flows), 9)
        self.assertIsInstance(model.tts.generator.duration_predictor.flows[1], nn.Identity)
        self.assertFalse(hasattr(model.tts, 'discriminator'))
        self.assertFalse(hasattr(model.tts.generator, 'posterior_encoder'))

    def test_unknown_architecture_keys_cannot_be_silently_discarded(self):
        state = fixture_model().state_dict()
        state['tts.future_required_module.weight'] = torch.ones(1)
        with self.assertRaisesRegex(ValueError, 'Unsupported'):
            inference_state(state)

    def test_package_format_selects_pruning_and_missing_used_weight_fails(self):
        original = fixture_model().state_dict()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/'manifest.json').write_text(json.dumps({'weights_format': FORMAT}))
            compact = inference_state(original)
            torch.save(compact, folder/'model.pth')
            model = fixture_model()
            load_weights(model, folder)
            self.assertEqual(set(model.state_dict()), set(compact))
            compact.pop('tts.generator.decoder.weight')
            torch.save(compact, folder/'model.pth')
            with self.assertRaisesRegex(RuntimeError, 'Missing key'):
                load_weights(fixture_model(), folder)

    def test_full_packages_still_load_all_weights_and_unknown_formats_fail(self):
        model = fixture_model()
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder/'manifest.json').write_text('{}')
            torch.save(model.state_dict(), folder/'model.pth')
            load_weights(model, folder)
            self.assertTrue(hasattr(model.tts, 'discriminator'))
            (folder/'manifest.json').write_text(json.dumps({'weights_format':'unknown'}))
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                load_weights(model, folder)


if __name__ == '__main__':
    unittest.main()
