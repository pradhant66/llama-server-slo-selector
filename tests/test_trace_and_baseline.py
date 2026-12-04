import json
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.evaluate_fixed_server import fixed_command, raw_server, server_props
from scripts.prepare_ultrachat_traces import collect_prompts, make_traces, write_traces
from scripts.run_completion_experiments import command_for
from scripts.slo_selector import load_trace


class TraceAndBaselineTests(unittest.TestCase):
    def test_collect_prompts_deduplicates_and_skips_truncated(self):
        pages = {
            0: {"num_rows_total": 200, "rows": [
                {"row_idx": 0, "row": {"prompt": "Hello world"}, "truncated_cells": []},
                {"row_idx": 1, "row": {"prompt": "skip"}, "truncated_cells": ["prompt"]},
            ]},
            100: {"num_rows_total": 200, "rows": [
                {"row_idx": 100, "row": {"prompt": "Hello world"}, "truncated_cells": []},
                {"row_idx": 101, "row": {"prompt": "Different prompt"}, "truncated_cells": []},
            ]},
        }
        prompts = collect_prompts(lambda offset: pages[offset], 2, 592)
        self.assertEqual({item["prompt"] for item in prompts}, {"Hello world", "Different prompt"})

    def test_trace_builder_has_disjoint_shifted_mix(self):
        prompts = [
            {"prompt": f"short {i}", "source_row_idx": i, "words": 40,
             "sha256": f"short-{i}"}
            for i in range(100)
        ] + [
            {"prompt": f"long {i}", "source_row_idx": 100 + i, "words": 400,
             "sha256": f"long-{i}"}
            for i in range(100)
        ]
        traces = make_traces(prompts, 20, 592, (20, 180), (250, 900),
                             0.3, 0.6, 0.3, 0.6, 0.05, 0.025)
        self.assertEqual(sum(item["words"] == 400 for item in traces["train"]), 6)
        self.assertEqual(sum(item["words"] == 400 for item in traces["stress"]), 12)
        self.assertEqual(traces["stress"][-1]["arrival_s"], 0.475)
        self.assertEqual(sum(item["words"] == 400 for item in traces["heldout_shift"]), 12)
        sets = [{item["sha256"] for item in trace} for trace in traces.values()]
        for left in range(len(sets)):
            for right in range(left + 1, len(sets)):
                self.assertFalse(sets[left] & sets[right])
        with tempfile.TemporaryDirectory() as directory:
            write_traces(Path(directory), traces, {"dataset": "fixture"})
            loaded = load_trace(Path(directory) / "train.jsonl")
            self.assertEqual(len(loaded), 20)
            manifest = json.loads((Path(directory) / "manifest.json").read_text())
            self.assertEqual(manifest["traces"]["stress"]["requests"], 20)

    def test_fixed_command_preserves_server_defaults(self):
        args = SimpleNamespace(server_bin="llama-server", model="m.gguf",
                               context_size=8192, server_option=None)
        command = fixed_command(args, 12345)
        self.assertNotIn("--parallel", command)
        self.assertNotIn("--batch-size", command)
        self.assertNotIn("--ubatch-size", command)
        self.assertEqual(command[command.index("--ctx-size") + 1], "8192")
        args.server_option = ["--batch-size=1024"]
        self.assertEqual(fixed_command(args, 12345)[-2:], ["--batch-size", "1024"])
        args.server_option = ["--parallel", "4"]
        self.assertEqual(fixed_command(args, 12345)[-2:], ["--parallel", "4"])
        args.server_option = ["--ctx-size=4096"]
        with self.assertRaises(ValueError):
            fixed_command(args, 12345)

    def test_fixed_runner_launches_raw_defaults_and_cleans_up(self):
        args = SimpleNamespace(server_bin="llama-server", model="m.gguf",
                               context_size=8192, server_option=None)
        process = SimpleNamespace(poll=lambda: None, terminate=mock.Mock(),
                                  wait=mock.Mock(), pid=42)
        with mock.patch("scripts.evaluate_fixed_server._pick_port", return_value=12345), \
             mock.patch("scripts.evaluate_fixed_server.subprocess.Popen", return_value=process) as popen, \
             mock.patch("scripts.evaluate_fixed_server._wait_for_server"), \
             mock.patch("scripts.evaluate_fixed_server._wait_for_completion_ready"):
            with raw_server(args) as (_process, base_url, command):
                self.assertEqual(base_url, "http://127.0.0.1:12345")
                self.assertNotIn("--parallel", command)
        self.assertEqual(popen.call_args.args[0], command)
        process.terminate.assert_called_once()

    def test_props_record_resolved_slots_and_context(self):
        response = io.BytesIO(b'{"total_slots":4,"default_generation_settings":{"n_ctx":8192}}')
        with mock.patch("scripts.evaluate_fixed_server.urllib.request.urlopen", return_value=response):
            self.assertEqual(server_props("http://fake"),
                             {"total_slots": 4, "total_context_tokens": 8192})

    def test_completion_runner_keeps_stress_ablation_paired(self):
        server, model, report = Path("server"), Path("model.gguf"), Path("report.json")
        plain = command_for("no-stress", server, model, report, 4.0)
        aware = command_for("stress-aware", server, model, report, 4.0)
        self.assertEqual(aware[:-2], plain)
        self.assertEqual(aware[-2:],
                         ["--stress-trace", "results/ultrachat-traces/stress.jsonl"])
        self.assertEqual(plain[plain.index("--ttft-limit-s") + 1], "4.0")
        throughput = command_for("throughput-only", server, model, report, 6.5)
        self.assertIn("--server-option=--cache-type-k=f16", throughput)


if __name__ == "__main__":
    unittest.main()
