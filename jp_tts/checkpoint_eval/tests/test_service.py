"""Catch immutable-version, inference-serialization, and API boundary regressions."""
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def components(self):
        from registry import Registry
        from engine import Evaluator
        from server import create_server
        return Registry, Evaluator, create_server

    def version(self, registry, name='v100k'):
        source = self.root / (name + '-source')
        source.mkdir()
        (source / 'model.pth').write_bytes(b'test-only-weights')
        (source / 'config.yaml').write_text('token_list: [a, b]\n')
        return registry.publish(name, source, {'label': name, 'epoch': 100, 'steps': 100000,
                                                'source': 'test fixture'})

    def test_publish_copies_weights_and_refuses_version_replacement(self):
        Registry, _, _ = self.components()
        registry = Registry(self.root / 'state')
        meta = self.version(registry)
        source = self.root / 'v100k-source'
        (source / 'model.pth').write_bytes(b'changed original')
        self.assertEqual((registry.path('v100k') / 'model.pth').read_bytes(), b'test-only-weights')
        self.assertEqual(meta['files']['model.pth'], hashlib.sha256(b'test-only-weights').hexdigest())
        with self.assertRaises(FileExistsError):
            registry.publish('v100k', source, {})

    def test_integrity_check_detects_modified_imported_weights(self):
        Registry, _, _ = self.components()
        registry = Registry(self.root / 'state')
        self.version(registry)
        (registry.path('v100k') / 'model.pth').write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            registry.verify('v100k')

    def test_invalid_version_cannot_escape_model_directory(self):
        Registry, _, _ = self.components()
        registry = Registry(self.root / 'state')
        for name in ['../outside', '/tmp/x', '', 'X/Y', 'a' * 80]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                registry.path(name)

    def evaluator(self, registry, hold=None):
        _, Evaluator, _ = self.components()

        class TestOnlySynthesizer:
            def synthesize(inner, text, params):
                if hold:
                    hold[0].set()
                    hold[1].wait(5)
                output = io.BytesIO()
                with wave.open(output, 'wb') as wav:
                    wav.setparams((1, 2, 22050, 0, 'NONE', 'not compressed'))
                    wav.writeframes(b'\x01\x00' * 2205)
                return output.getvalue(), {'sample_rate': 22050, 'duration_seconds': 0.1,
                                           'elapsed_seconds': 0.02, 'peak': 1 / 32768}

        return Evaluator(registry, threads=2, backend_factory=lambda *_: TestOnlySynthesizer())

    def test_synthesis_persists_playable_wav_and_reproducibility_metadata(self):
        Registry, _, _ = self.components()
        registry = Registry(self.root / 'state')
        self.version(registry)
        result = self.evaluator(registry).synthesize({'version': 'v100k', 'text': '今日は晴れです。', 'seed': 777})
        stored = json.loads((registry.root / 'runs' / result['id'] / 'result.json').read_text())
        self.assertEqual(stored['version'], 'v100k')
        self.assertEqual(stored['text'], '今日は晴れです。')
        self.assertEqual(stored['params']['seed'], 777)
        self.assertEqual(stored['rtf'], 0.2)
        self.assertEqual(stored['threads'], 2)
        self.assertEqual(stored['model_sha256'], hashlib.sha256(b'test-only-weights').hexdigest())
        with wave.open(str(registry.root / 'runs' / result['id'] / 'audio.wav')) as wav:
            self.assertEqual(wav.getnframes(), 2205)
            self.assertEqual(wav.getframerate(), 22050)

    def test_busy_inference_does_not_queue_second_model_or_change_rng(self):
        Registry, _, _ = self.components()
        registry = Registry(self.root / 'state')
        self.version(registry)
        entered, release = threading.Event(), threading.Event()
        engine = self.evaluator(registry, (entered, release))
        errors = []
        def first():
            try: engine.synthesize({'version': 'v100k', 'text': 'こんにちは。'})
            except Exception as error: errors.append(error)
        worker = threading.Thread(target=first)
        worker.start()
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(2))
        from engine import BusyError
        try:
            with self.assertRaises(BusyError):
                engine.synthesize({'version': 'v100k', 'text': '同時リクエスト。'})
        finally:
            release.set()
            worker.join(3)
        self.assertEqual(errors, [])

    def http(self, public_origin=None, lan_addresses=()):
        Registry, _, create_server = self.components()
        registry = Registry(self.root / 'state')
        self.version(registry)
        server = create_server(('127.0.0.1', 0), self.evaluator(registry), public_origin=public_origin,
                               lan_addresses=lan_addresses)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        def finish():
            server.shutdown(); server.server_close(); worker.join(2)
        self.addCleanup(finish)
        return f'http://127.0.0.1:{server.server_port}', registry

    def request(self, url, payload=None, raw=None):
        body = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else raw
        req = urllib.request.Request(url, data=body,
                                     headers={'Content-Type': 'application/json'} if body is not None else {})
        try: response = urllib.request.urlopen(req, timeout=5)
        except urllib.error.HTTPError as error: response = error
        with response:
            return response.status, response.headers, response.read()

    def test_http_supports_version_listing_synthesis_audio_and_history(self):
        base, _ = self.http()
        status, _, body = self.request(base + '/api/models')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['models'][0]['id'], 'v100k')
        status, _, body = self.request(base + '/api/synthesize', {'version': 'v100k', 'text': 'テストです。'})
        self.assertEqual(status, 201)
        run = json.loads(body)
        status, headers, audio = self.request(base + run['audio_url'])
        self.assertEqual(status, 200)
        self.assertIn('audio/wav', headers['Content-Type'])
        self.assertTrue(audio.startswith(b'RIFF'))
        status, _, body = self.request(base + '/api/runs')
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)['runs'][0]['id'], run['id'])
        self.assertEqual(self.request(base + '/')[0], 200)

    def test_http_rejects_bad_input_unknown_models_and_path_traversal(self):
        base, _ = self.http()
        cases = [({}, 400), ({'version': 'v100k', 'text': '  '}, 400),
                 ({'version': 'v100k', 'text': 'あ' * 201}, 400),
                 ({'version': 'missing', 'text': 'あ'}, 404),
                 ({'version': '../escape', 'text': 'あ'}, 400),
                 ({'version': 'v100k', 'text': 'あ', 'seed': True}, 400),
                 ({'version': 'v100k', 'text': 'あ', 'noise_scale': float('nan')}, 400),
                 ({'version': 'v100k', 'text': 'あ', 'speed': 0}, 400),
                 ([], 400)]
        for payload, want in cases:
            with self.subTest(payload=payload):
                self.assertEqual(self.request(base + '/api/synthesize', payload)[0], want)
        self.assertEqual(self.request(base + '/api/synthesize', raw=b'{broken')[0], 400)
        self.assertEqual(self.request(base + '/api/synthesize', raw=b' ' * 9000)[0], 413)
        self.assertEqual(self.request(base + '/api/runs/../../etc/passwd/audio')[0], 404)

    def test_cross_origin_post_cannot_start_inference(self):
        base, _ = self.http()
        request = urllib.request.Request(base + '/api/synthesize',
            data=json.dumps({'version': 'v100k', 'text': 'こんにちは。'}).encode(),
            headers={'Content-Type': 'application/json', 'Origin': 'https://unrelated.example'})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=5)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()
        self.assertEqual(json.loads(self.request(base + '/api/runs')[2])['runs'], [])

    def test_funnel_host_allows_same_origin_synthesis_and_audio_only_when_configured(self):
        origin = 'https://thor.example.ts.net'
        base, _ = self.http(public_origin=origin)
        def call(path, body=None, host='thor.example.ts.net', request_origin=origin):
            headers = {'Host': host}
            if body is not None:
                headers.update({'Content-Type': 'application/json', 'Origin': request_origin})
            req = urllib.request.Request(base + path,
                data=json.dumps(body).encode() if body is not None else None, headers=headers)
            try: response = urllib.request.urlopen(req, timeout=5)
            except urllib.error.HTTPError as error: response = error
            with response: return response.status, response.read()
        self.assertEqual(call('/')[0], 200)
        self.assertEqual(call('/api/models')[0], 200)
        payload = {'version': 'v100k', 'text': 'こんにちは。'}
        status, result = call('/api/synthesize', payload)
        self.assertEqual(status, 201)
        self.assertTrue(call(json.loads(result)['audio_url'])[1].startswith(b'RIFF'))
        for foreign in ['https://unrelated.example', 'http://thor.example.ts.net', 'null']:
            with self.subTest(origin=foreign):
                self.assertEqual(call('/api/synthesize', payload, request_origin=foreign)[0], 403)
        self.assertEqual(call('/', host='attacker.example')[0], 403)
        self.assertEqual(self.request(base + '/api/health')[0], 200)

    def test_funnel_domain_is_rejected_without_explicit_configuration(self):
        base, _ = self.http()
        req = urllib.request.Request(base + '/', headers={
            'Host': 'thor.example.ts.net', 'X-Forwarded-Host': 'localhost'})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()

    def test_public_origin_must_be_one_explicit_https_origin(self):
        from server import normalize_public_origin
        self.assertEqual(normalize_public_origin('https://THOR.example.ts.net'),
                         'https://thor.example.ts.net')
        for bad in ['http://thor.example.ts.net', 'https://*.ts.net',
                    'https://thor.example.ts.net/path', 'https://user@thor.example.ts.net',
                    'https://thor.example.ts.net?x=1', 'https://thor.example.ts.net#x',
                    'https://thor.example.ts.net:bad']:
            with self.subTest(origin=bad), self.assertRaises(ValueError):
                normalize_public_origin(bad)

    def test_configured_lan_hosts_support_http_synthesis_and_reject_other_origins(self):
        base, _ = self.http(lan_addresses=['192.168.3.11', '192.168.3.117'])
        port = base.rsplit(':', 1)[1]
        for host in ['192.168.3.11', '192.168.3.117']:
            authority = f'{host}:{port}'
            for origin, expected in [(f'http://{authority}', 201),
                                     ('http://192.168.3.55:18765', 403),
                                     (f'https://{authority}', 403), ('https://[', 403)]:
                req = urllib.request.Request(base + '/api/synthesize',
                    data=json.dumps({'version': 'v100k', 'text': '内網テストです。'}).encode(),
                    headers={'Host': authority, 'Origin': origin, 'Content-Type': 'application/json'})
                try: response = urllib.request.urlopen(req, timeout=5)
                except urllib.error.HTTPError as error: response = error
                with response: self.assertEqual(response.status, expected)
        req = urllib.request.Request(base + '/', headers={'Host': f'192.168.3.55:{port}'})
        with self.assertRaises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(error.exception.code, 403)
        error.exception.close()

    def test_listeners_require_explicit_loopback_or_private_ipv4(self):
        from server import normalize_listen_addresses
        self.assertEqual(normalize_listen_addresses(['localhost', '192.168.3.11', '127.0.0.1']),
                         ['127.0.0.1', '192.168.3.11'])
        for address in ['192.168.55.1', '172.17.0.1', '100.64.38.65']:
            self.assertEqual(normalize_listen_addresses([address]), [address])
        for address in ['0.0.0.0', '8.8.8.8', '::', 'example.com', '224.0.0.1']:
            with self.subTest(address=address), self.assertRaises(ValueError):
                normalize_listen_addresses([address])

    def test_invalid_model_package_is_not_published_or_listed(self):
        Registry, _, _ = self.components()
        registry = Registry(self.root / 'state')
        incomplete = self.root / 'incomplete'
        incomplete.mkdir()
        (incomplete / 'model.pth').write_bytes(b'weights without config')
        with self.assertRaises(ValueError):
            registry.publish('incomplete', incomplete, {})
        self.assertEqual(registry.list(), [])
        self.assertFalse(registry.path('incomplete').exists())

    def test_history_never_reads_unpublished_staging_results(self):
        Registry, _, _ = self.components()
        registry = Registry(self.root / 'state')
        staging = registry.root / 'runs' / '.run-in-progress'
        staging.mkdir()
        (staging / 'result.json').write_text('{"partially_written":')
        self.assertEqual(self.evaluator(registry).history(), [])


if __name__ == '__main__':
    unittest.main()
