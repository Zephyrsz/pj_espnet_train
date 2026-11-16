import hashlib
from pathlib import Path
import tempfile
import unittest

from checkpoint_tools.transfer import download_plan


class TransferTests(unittest.TestCase):
    def test_verified_download_publishes_all_files_after_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            destination=Path(temp)/'download'
            payload=b'weights'
            plan={'schema_version':1,'files':[{'remote':'/exp/1epoch.pth','local':'epoch-1/model.pth',
                    'sha256':hashlib.sha256(payload).hexdigest(),'bytes':len(payload)}]}
            def fetch(remote,path):path.write_bytes(payload)
            download_plan(plan,destination,fetch=fetch)
            self.assertEqual((destination/'epoch-1/model.pth').read_bytes(),payload)
            with self.assertRaises(FileExistsError):download_plan(plan,destination,fetch=fetch)

    def test_bad_hash_or_interrupted_transfer_never_publishes_destination(self):
        with tempfile.TemporaryDirectory() as temp:
            destination=Path(temp)/'download'
            plan={'schema_version':1,'files':[{'remote':'/exp/model.pth','local':'model.pth','sha256':'a'*64}]}
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                download_plan(plan,destination,fetch=lambda remote,path:path.write_bytes(b'wrong'))
            self.assertFalse(destination.exists())
            def fail(remote,path):path.write_bytes(b'partial');raise OSError('connection lost')
            with self.assertRaises(OSError):download_plan(plan,destination,fetch=fail)
            self.assertFalse(destination.exists())

    def test_path_traversal_is_rejected_before_fetching(self):
        with tempfile.TemporaryDirectory() as temp:
            calls=[]
            for name in ('../secret','/absolute','a/../../secret','a\\..\\secret'):
                plan={'schema_version':1,'files':[{'remote':'/exp/model.pth','local':name,'sha256':'a'*64}]}
                with self.subTest(name=name),self.assertRaises(ValueError):
                    download_plan(plan,Path(temp)/'download',fetch=lambda *args:calls.append(args))
            self.assertEqual(calls,[])


if __name__=='__main__':unittest.main()
