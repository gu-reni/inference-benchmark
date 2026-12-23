import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import HTTPError

from compare import compare, summarize


class Fixture(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.requests.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
        result = dict(top5_indices=[1, 2, 3, 4, 5], top5_values=[9, 8, 7, 6, 5],
                      inference_time_us=1000)
        if self.path == "/py":
            result.update(self.server.override)
        self.send_response(500 if self.path == "/error" else 200)
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())

    def log_message(self, *args):
        pass


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Fixture)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join()
        cls.server.server_close()

    def setUp(self):
        self.server.override = {}
        self.server.requests = []

    def run_pair(self, **changes):
        self.server.override = changes
        return compare(self.url+"/cpp", self.url+"/py", b"fixture", count=2, warmup=1)

    def test_rounds(self):
        result = self.run_pair(top5_values=[9.0001, 8, 7, 6, 5], inference_time_us=2000)
        self.assertEqual([p for p, _ in self.server.requests],
                         ["/py", "/cpp", "/cpp", "/py", "/py", "/cpp"])
        self.assertTrue(all(img == b"fixture" for _, img in self.server.requests))
        self.assertEqual(len(result["samples"]), 2)
        self.assertEqual(result["stats"]["python"]["inference"]["mean_ms"], 2)
        self.assertGreater(result["stats"]["cpp"]["http"]["p99_ms"], 0)

    def test_percentiles(self):
        self.assertEqual(summarize([3000, 1000, 2000]),
                         {"mean_ms": 2, "p50_ms": 2, "p99_ms": 3})
        self.assertEqual(summarize([1000])["p50_ms"], 1)
        self.assertEqual(summarize(range(1, 101))["p99_ms"], .099)

    def test_mismatched_classes(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.run_pair(top5_indices=[2, 1, 3, 4, 5])

    def test_score_drift(self):
        with self.assertRaisesRegex(ValueError, "tolerance"):
            self.run_pair(top5_values=[10, 8, 7, 6, 5])

    def test_invalid_results(self):
        for fields in [{"top5_indices": [0]*5}, {"top5_values": [float("nan")]*5},
                       {"inference_time_us": -2}, {"inference_time_us": True}]:
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.run_pair(**fields)

    def test_http_failure(self):
        with self.assertRaises(HTTPError):
            compare(self.url+"/error", self.url+"/py", b"fixture", count=1, warmup=0)


if __name__ == "__main__":
    unittest.main()
