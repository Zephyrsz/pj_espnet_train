"""Guard against waiting forever on an exited, unreaped Linux service process."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class LifecycleTests(unittest.TestCase):
    def test_lan_discovery_uses_assigned_private_addresses_on_enabled_interfaces(self):
        from deploy import lan_listen_addresses
        interfaces = [
            {'flags': ['UP'], 'addr_info': [{'family': 'inet', 'local': address}]}
            for address in ['192.168.3.11', '192.168.3.117', '100.64.38.65', '172.17.0.1', '8.8.8.8']]
        interfaces += [{'flags': [], 'addr_info': [{'family': 'inet', 'local': '10.0.0.1'}]}]
        self.assertEqual(lan_listen_addresses(interfaces),
                         ['127.0.0.1', '192.168.3.11', '192.168.3.117', '100.64.38.65', '172.17.0.1'])

    def test_zombie_or_missing_process_is_not_a_running_service(self):
        from deploy import process_is_live
        cases = [(None, False), ('2924177 (python) Z 1 2924177', False),
                 ('2924177 (python) X 1 2924177', False),
                 ('2924177 (python) S 1 2924177', True),
                 ('2924177 (python worker) R 1 2924177', True)]
        for state, want in cases:
            with self.subTest(state=state):
                self.assertEqual(process_is_live(state), want)


if __name__ == '__main__': unittest.main()
