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
        from registry import Registry
        self.registry = Registry(self.root / "data")
        package = self.root / "package"
        package.mkdir()
        (package / "model.pth").write_bytes(b"test weights")
        (package / "config.yaml").write_text("token_list: [a]\n")
        (package / "tokens.txt").write_text("a\n")
        self.registry.import_package(package, "jsut-100k", "100k")

    def evaluator(self):
        from engine import Evaluator
        class Backend:
            def synthesize(self, text, params):
                output = io.BytesIO()
                with wave.open(output, "wb") as wav:
                    wav.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
                    wav.writeframes(b"\x01\x00" * 2205)
                return output.getvalue(), {"sample_rate": 22050, "duration_seconds": .1,
                                          "elapsed_seconds": .02, "peak": .01}
        return Evaluator(self.registry, backend_factory=lambda *_: Backend())

    def test_validation_enforces_text_and_parameter_bounds(self):
        from engine import validate
        version, text, params = validate({"version": "jsut-100k", "text": "  こんにちは。  "})
        self.assertEqual((version, text, params["seed"]), ("jsut-100k", "こんにちは。", 777))
        for payload in ({"version": "../bad", "text": "a"},
                        {"version": "jsut-100k", "text": "あ" * 201},
                        {"version": "jsut-100k", "text": "あ", "seed": True},
                        {"version": "jsut-100k", "text": "あ", "speed": 2}):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                validate(payload)

    def test_synthesis_persists_wav_and_history_metadata(self):
        evaluator = self.evaluator()
        result = evaluator.synthesize({"version": "jsut-100k", "text": "今日は晴れです。"})
        run = self.registry.root / "runs" / result["id"]
        self.assertTrue((run / "audio.wav").read_bytes().startswith(b"RIFF"))
        self.assertEqual(evaluator.history()[0]["id"], result["id"])
        self.assertEqual(result["rtf"], .2)
        self.assertEqual(self.evaluator().history()[0]["id"], result["id"])

    def test_identical_snapshot_ids_in_two_experiments_load_separate_backends(self):
        from registry import Registry
        other=Registry(self.root/'other')
        package=self.root/'package'
        (package/'model.pth').write_bytes(b'other weights')
        other.import_package(package,'jsut-100k','Other 100k')
        evaluator=self.evaluator()
        evaluator.catalog.register(other.root,'another','Another training')
        factory=evaluator.factory;loads=[]
        def tracked(folder,threads):
            loads.append(str(folder));return factory(folder,threads)
        evaluator.factory=tracked
        a=evaluator.synthesize({'version':'jsut-100k','text':'こんにちは。'})
        b=evaluator.synthesize({'experiment':'another','version':'jsut-100k','text':'こんにちは。'})
        evaluator.synthesize({'experiment':'another','version':'jsut-100k','text':'再試験です。'})
        self.assertEqual(len(loads),2)
        self.assertNotEqual(a['model_sha256'],b['model_sha256'])
        self.assertEqual(a['experiment_id'],'local')
        self.assertEqual(b['experiment_label'],'Another training')

    def test_http_registers_local_training_directory_and_queries_models_by_experiment(self):
        base=self.start_server(self.evaluator())
        payload=json.dumps({'path':str(self.registry.versions),'id':'mounted','label':'Mounted training'}).encode()
        request=urllib.request.Request(base+'/api/experiments',data=payload,
            headers={'Content-Type':'application/json','Origin':base})
        with urllib.request.urlopen(request) as response:
            self.assertEqual(response.status,201)
        with urllib.request.urlopen(base+'/api/models?experiment=mounted') as response:
            model=json.load(response)['models'][0]
        self.assertEqual(model['experiment_id'],'mounted')
        with urllib.request.urlopen(base+'/api/experiments') as response:
            self.assertEqual(len(json.load(response)['experiments']),2)
        bad=urllib.request.Request(base+'/api/experiments',data=payload,
            headers={'Content-Type':'application/json','Origin':'https://example.com'})
        with self.assertRaises(urllib.error.HTTPError) as raised:urllib.request.urlopen(bad)
        self.assertEqual(raised.exception.code,403)

    def start_server(self, evaluator):
        from server import create_server
        server = create_server(("127.0.0.1", 0), evaluator)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), worker.join(2)))
        return f"http://127.0.0.1:{server.server_port}"

    def test_compact_http_requires_origin_and_registers_result_for_comparison(self):
        import torch
        from registry import write_json
        from checkpoint_tools.inference_weights import ESPNET_COMMIT
        package=self.root/'compact-input';package.mkdir()
        torch.save({'tts.generator.text_encoder.emb.weight':torch.ones(2,3),
                    'tts.discriminator.weight':torch.ones(9)},package/'model.pth')
        (package/'config.yaml').write_text('tts: vits\ntoken_list: [a]\n')
        (package/'tokens.txt').write_text('a\n')
        write_json(package/'provenance.json',{'espnet_commit':ESPNET_COMMIT})
        self.registry.import_package(package,'full','Full')
        evaluator=self.evaluator();base=self.start_server(evaluator)
        data=json.dumps({'path':str(self.registry.path('full'))}).encode()
        def request(origin):
            headers={'Content-Type':'application/json'}
            if origin:headers['Origin']=origin
            return urllib.request.urlopen(urllib.request.Request(base+'/api/compact',data=data,headers=headers))
        for origin in (None,'https://example.com'):
            with self.assertRaises(urllib.error.HTTPError) as raised:request(origin)
            self.assertEqual(raised.exception.code,403)
        with request(base) as response:
            result=json.load(response)
            self.assertEqual(response.status,201)
        self.assertEqual(result['manifest']['id'],'full-infer-fp32')
        self.assertEqual(Path(result['destination']),self.registry.path('full-infer-fp32'))
        self.assertEqual(result['comparison']['source']['version'],'full')
        self.assertEqual(result['comparison']['compact']['version'],'full-infer-fp32')
        self.assertEqual(evaluator.health()['activity']['state'],'idle')
        with urllib.request.urlopen(base+'/api/models?experiment='+result['comparison']['compact']['experiment']) as response:
            self.assertIn('full-infer-fp32',[m['id'] for m in json.load(response)['models']])
        with self.assertRaises(urllib.error.HTTPError) as raised:request(base)
        self.assertEqual(raised.exception.code,409)

    def test_compact_shares_synthesis_busy_lock(self):
        from engine import BusyError
        evaluator=self.evaluator()
        evaluator._lock.acquire()
        try:
            with self.assertRaises(BusyError):evaluator.compact({'path':str(self.registry.path('jsut-100k'))})
        finally:evaluator._lock.release()

    def test_http_rejects_cross_origin_invalid_json_and_unsafe_host(self):
        base = self.start_server(self.evaluator())
        cases = [({"Origin": "https://example.com"}, b'{}', 403),
                 ({}, b'{broken', 400),
                 ({"Content-Type": "text/plain"}, b'{}', 415),
                 ({"Host": "example.com"}, b'{}', 403)]
        for headers, data, status in cases:
            request = urllib.request.Request(base + "/api/synthesize", data=data,
                headers={"Content-Type": "application/json", **headers})
            with self.subTest(status=status), self.assertRaises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(request)
            self.assertEqual(raised.exception.code, status)

    def test_concurrent_request_gets_busy_without_starting_second_synthesis(self):
        evaluator = self.evaluator()
        factory = evaluator.factory
        entered, release = threading.Event(), threading.Event()
        calls = []
        def blocking_factory(*args):
            backend = factory(*args)
            original = backend.synthesize
            def synthesize(*args):
                calls.append(1)
                entered.set()
                if not release.wait(5):
                    raise TimeoutError('test release not signaled')
                return original(*args)
            backend.synthesize = synthesize
            return backend
        evaluator.factory = blocking_factory
        base = self.start_server(evaluator)
        payload = {"version": "jsut-100k", "text": "こんにちは。"}
        def send():
            request = urllib.request.Request(base + "/api/synthesize",
                data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=6) as response:
                return json.load(response)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(send)
            try:
                self.assertTrue(entered.wait(3))
                with self.assertRaises(urllib.error.HTTPError) as raised:
                    send()
                self.assertEqual(raised.exception.code, 409)
                self.assertEqual(raised.exception.headers['Retry-After'], '3')
                self.assertEqual(len(calls), 1)
            finally:
                release.set()
            self.assertEqual(first.result()['version'], 'jsut-100k')
        self.assertEqual(evaluator.health()['activity']['state'], 'idle')

    def test_http_health_models_synthesize_and_static_page(self):
        from server import create_server
        server = create_server(("127.0.0.1", 0), self.evaluator())
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(lambda: (server.shutdown(), server.server_close(), worker.join(2)))
        base = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(base + "/api/models") as response:
            self.assertEqual(json.load(response)["models"][0]["id"], "jsut-100k")
        with urllib.request.urlopen(base + "/") as response:
            self.assertIn(b"synthesis-form", response.read())
        payload = json.dumps({"version": "jsut-100k", "text": "日本語の試験です。"}).encode()
        request = urllib.request.Request(base + "/api/synthesize", data=payload,
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request) as response:
            result = json.load(response)
        self.assertEqual(result["version"], "jsut-100k")
        with urllib.request.urlopen(base + result['metadata_url']) as response:
            self.assertIn('attachment;', response.headers.get('Content-Disposition', ''))
            self.assertEqual(json.load(response)['id'], result['id'])
        with urllib.request.urlopen(base + result['audio_url']) as response:
            self.assertEqual(response.headers['Content-Type'], 'audio/wav')
            self.assertTrue(response.read().startswith(b'RIFF'))
