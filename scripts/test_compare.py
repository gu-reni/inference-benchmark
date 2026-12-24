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
                      top5_probabilities=[.6,.2,.1,.05,.01], inference_time_us=1000)
        if self.path == "/py":
            result.update(self.server.override)
        self.send_response(500 if self.path == "/error" else 200)
        self.end_headers()
        self.wfile.write(json.dumps(result).encode())

    def log_message(self, *args):
        pass


class Checks(unittest.TestCase):
    def test_phase_validation(self):
        for bad in (None, {}, {"model": 999, "decode": 1, "preprocess": 1, "postprocess": 2},
                    {"model": 1000, "decode": 1, "preprocess": -1, "postprocess": 2}):
            with self.assertRaisesRegex(ValueError, "invalid stage timings"):
                self.run_pair(timings_us=bad)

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
                         {"mean_ms": 2, "p50_ms": 2, "p95_ms": 3, "p99_ms": 3})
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

    def test_probabilities(self):
        for probs in (None, [1]*5, [.6,.2,.1,.05,-.01], [.6,.1,.2,.05,.01], [.5,.2,.1,.05,.01]):
            with self.subTest(probs=probs), self.assertRaises(ValueError):
                self.run_pair(top5_probabilities=probs)

    def test_metadata(self):
        report = self.run_pair(top5_probabilities=[.600001,.2,.1,.05,.01])
        self.assertAlmostEqual(report["max_probability_delta"], .000001)
        self.assertEqual([r["first"] for r in report["samples"]], ["cpp", "python"])
        self.assertEqual(summarize(range(1,101))["p95_ms"], .095)
        with self.assertRaises(ValueError):
            compare("", "", b"a", interval=-1)

    def test_http_failure(self):
        with self.assertRaises(HTTPError):
            compare(self.url+"/error", self.url+"/py", b"fixture", count=1, warmup=0)


if __name__ == "__main__":
    unittest.main()
