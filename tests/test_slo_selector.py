import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts.compare_slo_reports import compare
from tests.llama_server_test_utils import _wait_for_server
from scripts.slo_selector import (
    Candidate,
    RequestResult,
    TraceRequest,
    Trial,
    build_parser,
    choose_next_candidate,
    feasible,
    make_grid,
    nearest_rank_p95,
    parse_cache_types,
    parse_process_memory_csv,
    server_command,
    stream_completion,
    summarize_replay,
    synthetic_trace,
    run_search,
    run_candidate,
)


class SelectorTests(unittest.TestCase):
    def test_streaming_client_records_first_token_and_final_count(self):
        response = io.BytesIO(
            b'data: {"content":"A","tokens":[101],"stop":false}\n\n'
            b'data: {"content":"B","tokens":[102],"stop":false}\n\n'
            b'data: {"content":"","stop":true,"timings":{"predicted_n":2}}\n\n'
            b'data: [DONE]\n\n'
        )
        with mock.patch("scripts.slo_selector.urllib.request.urlopen", return_value=response) as urlopen:
            result = stream_completion(
                "http://127.0.0.1:1", TraceRequest("hello", 0), 0, 2, 1
            )
        self.assertIsNone(result.error)
        self.assertIsNotNone(result.ttft_s)
        self.assertGreaterEqual(result.ttft_s, 0)
        self.assertEqual(result.tokens, 2)
        payload = urlopen.call_args.args[0].data.decode("utf-8")
        self.assertIn('"stream": true', payload)
        self.assertIn('"cache_prompt": false', payload)

    def test_p95_and_failed_requests(self):
        self.assertEqual(nearest_rank_p95(list(range(1, 101))), 95)
        candidate = Candidate(2, 512, 256)
        results = [
            RequestResult(0.2, 10, 1.0, 2.0),
            RequestResult(0.8, 10, 1.1, 2.1),
            RequestResult(None, 0, 1.2, 2.2, "HTTP 500"),
        ]
        trial = summarize_replay(candidate, "screen", results, 8000)
        self.assertEqual(trial.p95_ttft_s, 0.8)
        self.assertEqual(trial.errors, 1)
        self.assertFalse(feasible(trial, 1.0, 10000))

    def test_candidate_budget_order_stays_unique_and_finds_neighbors(self):
        grid = make_grid([1, 2, 4, 8], [512, 1024, 2048], [256, 512])
        self.assertEqual(len(grid), 24)
        tested = []
        for _ in range(12):
            candidate = choose_next_candidate(grid, tested, 2.0, 20000)
            self.assertNotIn(candidate, [trial.candidate for trial in tested])
            tested.append(Trial(candidate, "screen", 1.0, candidate.parallel, 10000, 0, 50, 1.0))
        self.assertEqual(len(tested), 12)

    def test_cache_precision_expands_grid_and_uses_same_flash_attention(self):
        self.assertEqual(parse_cache_types("q8_0,f16,q8_0"), ["f16", "q8_0"])
        grid = make_grid([4, 8], [1024], [512], ["f16", "q8_0"])
        self.assertEqual(len(grid), 4)
        self.assertEqual({item.cache_type for item in grid}, {"f16", "q8_0"})
        for candidate in grid:
            command = server_command("/bin/llama-server", "/tmp/model.gguf", candidate, 2048, "on")
            self.assertEqual(command[command.index("--flash-attn") + 1], "on")
            self.assertEqual(command[command.index("--cache-type-k") + 1], candidate.cache_type)
            self.assertEqual(command[command.index("--cache-type-v") + 1], candidate.cache_type)
        with self.assertRaisesRegex(ValueError, "flash-attn on"):
            server_command("/bin/llama-server", "/tmp/model.gguf", grid[1], 2048)

    def test_unified_kv_is_explicit_and_recordable(self):
        candidate = Candidate(4, 2048, 512)
        old = server_command("/bin/llama-server", "/tmp/model.gguf", candidate, 2048)
        unified = server_command("/bin/llama-server", "/tmp/model.gguf", candidate,
                                 2048, kv_unified=True)
        self.assertNotIn("--kv-unified", old)
        self.assertIn("--kv-unified", unified)
        args = build_parser().parse_args([
            "--server-bin", "/tmp/llama-server", "--model", "/tmp/model.gguf",
            "--ttft-limit-s", "6.5", "--memory-limit-mib", "5300", "--kv-unified",
        ])
        self.assertTrue(args.kv_unified)

    def test_quantized_cache_requires_explicit_flash_attention(self):
        args = build_parser().parse_args([
            "--server-bin", "/tmp/llama-server", "--model", "/tmp/model.gguf",
            "--ttft-limit-s", "6.5", "--memory-limit-mib", "5300",
            "--cache-types", "f16,q8_0",
        ])
        with self.assertRaisesRegex(ValueError, "flash-attn on"):
            run_search(args)

    def test_memory_parser_and_command(self):
        self.assertEqual(parse_process_memory_csv("17, 900 MiB\n42, 1024 MiB", 42), 1024)
        self.assertIsNone(parse_process_memory_csv("17, 900 MiB", 42))
        command = server_command("/bin/llama-server", "/tmp/model.gguf", Candidate(4, 1024, 256), 2048)
        self.assertEqual(command[5:9], ["--parallel", "4", "--ctx-size", "8192"])
        self.assertEqual(command[-2:], ["--fit", "off"])

    def test_synthetic_traces_are_reproducible_and_disjoint(self):
        first = synthetic_trace(100, 592, 0.2)
        self.assertEqual(first, synthetic_trace(100, 592, 0.2))
        heldout = synthetic_trace(100, 593, 0.2)
        self.assertTrue({item.prompt for item in first}.isdisjoint({item.prompt for item in heldout}))
        self.assertEqual(len(first), 100)
        self.assertEqual(sum(len(item.prompt.split()) > 500 for item in first), 30)

    def test_whole_search_respects_candidate_budget_and_checks_heldout(self):
        def fake_run(candidate, trace, phase, _args):
            return Trial(candidate, phase, 0.5, candidate.parallel * 10.0, 1000, 0, len(trace), 1.0)

        with tempfile.TemporaryDirectory() as directory:
            binary = f"{directory}/llama-server"
            model = f"{directory}/model.gguf"
            for path in (binary, model):
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("placeholder")
            args = build_parser().parse_args([
                "--server-bin", binary, "--model", model,
                "--ttft-limit-s", "2", "--memory-limit-mib", "2000",
                "--screen-requests", "6", "--full-requests", "12",
            ])
            with mock.patch("scripts.slo_selector.shutil.which", return_value="/usr/bin/nvidia-smi"), \
                 mock.patch("scripts.slo_selector.run_candidate", side_effect=fake_run):
                report = run_search(args)
        self.assertEqual(report["grid_size"], 24)
        self.assertEqual(report["candidates_tested"], 12)
        self.assertTrue(report["heldout_feasible"])
        self.assertEqual(len(report["heldout_replays"]), 3)
        self.assertEqual(report["heldout_violation_rate"], 0.0)
        self.assertIn("--parallel", report["server_command"])

    def test_report_comparison_rejects_mismatched_workloads(self):
        common = {
            "model": "model.gguf", "server_bin": "llama-server",
            "context_per_slot": 2048, "training_trace": "synthetic seed=592",
            "limits": {"p95_ttft_s": 2, "peak_gpu_mib": 20000},
            "grid_size": 24,
        }
        bounded = {
            **common, "strategy": "bounded", "candidates_tested": 12,
            "winner": {"throughput_tps": 90}, "heldout_feasible": True,
        }
        grid = {
            **common, "strategy": "grid", "candidates_tested": 24,
            "best_feasible_grid": {"throughput_tps": 100},
        }
        comparison = compare(bounded, grid)
        self.assertAlmostEqual(comparison["throughput_fraction"], 0.9)
        self.assertEqual(
            comparison["throughput_fraction_basis"],
            "bounded confirmed replay / best feasible grid screening replay",
        )
        with self.assertRaises(ValueError):
            compare(bounded, {**grid, "training_trace": "other trace"})
        with self.assertRaisesRegex(ValueError, "cache_types"):
            compare({**bounded, "cache_types": ["f16", "q8_0"]},
                    {**grid, "cache_types": ["f16"]})
        with self.assertRaisesRegex(ValueError, "kv_unified"):
            compare({**bounded, "kv_unified": True}, {**grid, "kv_unified": False})

    def test_report_comparison_counts_all_server_runs(self):
        common = {
            "model": "m", "server_bin": "s", "context_per_slot": 2048,
            "training_trace": "t", "limits": {"p95_ttft_s": 8, "peak_gpu_mib": 5300},
            "grid_size": 24,
        }
        bounded = {
            **common, "strategy": "bounded", "candidates_tested": 12,
            "screened": [None] * 12, "confirmed": [None] * 3,
            "heldout_replays": [None] * 3,
            "winner": {"throughput_tps": 104.4},
            "heldout_throughput_mean_tps": 103.0,
            "heldout_feasible": True,
        }
        grid = {
            **common, "strategy": "grid", "candidates_tested": 24,
            "screened": [None] * 24, "confirmed": [None] * 3,
            "heldout_replays": [None] * 3,
            "best_feasible_grid": {"throughput_tps": 104.1},
            "winner": {"throughput_tps": 103.9},
            "heldout_throughput_mean_tps": 102.0,
        }
        comparison = compare(bounded, grid)
        self.assertEqual(comparison["bounded_server_runs"], 18)
        self.assertEqual(comparison["grid_server_runs"], 30)
        self.assertGreater(comparison["throughput_fraction"], 1.0)
        self.assertAlmostEqual(comparison["heldout_throughput_fraction"], 103 / 102)

    def test_search_stops_after_missing_runtime_library(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = f"{directory}/llama-server"
            model = f"{directory}/model.gguf"
            for path in (binary, model):
                with open(path, "w", encoding="utf-8") as handle:
                    handle.write("placeholder")
            args = build_parser().parse_args([
                "--server-bin", binary, "--model", model,
                "--ttft-limit-s", "2", "--memory-limit-mib", "2000",
                "--strategy", "grid", "--screen-requests", "6", "--full-requests", "12",
            ])
            failed = Trial(Candidate(1, 512, 256), "screen", None, 0, None, 12, 12, 0,
                           "llama-server exited with code 127 before becoming ready")
            with mock.patch("scripts.slo_selector.shutil.which", return_value="/usr/bin/nvidia-smi"), \
                 mock.patch("scripts.slo_selector.run_candidate", return_value=failed) as run:
                with self.assertRaisesRegex(RuntimeError, "CUDA module"):
                    run_search(args)
            run.assert_called_once()

    def test_stress_trace_constrains_selection_and_keeps_heldout_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "llama-server"
            model = root / "model.gguf"
            binary.write_text("placeholder")
            model.write_text("placeholder")
            paths = {}
            for name in ("train", "stress", "heldout", "heldout_shift"):
                path = root / f"{name}.jsonl"
                path.write_text("".join(
                    json.dumps({"prompt": f"{name} {index}", "arrival_s": index * 0.1}) + "\n"
                    for index in range(6)
                ))
                paths[name] = str(path)
            args = build_parser().parse_args([
                "--server-bin", str(binary), "--model", str(model),
                "--ttft-limit-s", "8", "--memory-limit-mib", "5300",
                "--parallel", "1,4,8", "--batch-size", "512", "--ubatch-size", "256",
                "--trial-budget", "3", "--screen-requests", "6", "--full-requests", "6",
                "--trace", paths["train"], "--stress-trace", paths["stress"],
                "--validation-trace", paths["heldout"],
                "--shifted-validation-trace", paths["heldout_shift"],
            ])

            def fake_run(candidate, trace, phase, _args):
                memory = 5500 if phase == "stress" and candidate.parallel == 8 else 5000
                return Trial(candidate, phase, 6.0, candidate.parallel * 10.0,
                             memory, 0, len(trace), 1.0)

            with mock.patch("scripts.slo_selector.shutil.which", return_value="nvidia-smi"), \
                 mock.patch("scripts.slo_selector.run_candidate", side_effect=fake_run):
                report = run_search(args)
            self.assertEqual(report["winner"]["candidate"]["parallel"], 4)
            self.assertEqual(len(report["stress_screened"]), 3)
            self.assertTrue(report["heldout_feasible"])
            self.assertTrue(report["shifted_heldout_feasible"])

    def test_candidate_run_passes_exact_flags_to_existing_launcher(self):
        candidate = Candidate(4, 1024, 256)
        trace = [TraceRequest("test prompt", 0)]
        args = SimpleNamespace(
            server_bin="/tmp/llama-server", model="/tmp/model.gguf",
            context_per_slot=2048, warmup_requests=1, n_predict=32, timeout_s=10,
        )

        @contextlib.contextmanager
        def fake_server(**kwargs):
            self.assertEqual(kwargs["host"], "127.0.0.1")
            self.assertEqual(kwargs["extra_args"][:4], ["--parallel", "4", "--ctx-size", "8192"])
            yield {"base_url": "http://fake", "process": SimpleNamespace(pid=42)}

        testcase = self

        class FakeSampler:
            peak_mib = 1234

            def __init__(self, pid):
                self.assert_pid = pid

            def __enter__(self):
                testcase.assertEqual(self.assert_pid, 42)
                return self

            def __exit__(self, *_args):
                pass

        expected = Trial(candidate, "screen", 0.5, 100, None, 0, 1, 1)
        with mock.patch("scripts.slo_selector.start_llama_server", side_effect=fake_server), \
             mock.patch("scripts.slo_selector.ProcessMemorySampler", FakeSampler), \
             mock.patch("scripts.slo_selector.stream_completion",
                        return_value=RequestResult(0.1, 32, 0, 1)), \
             mock.patch("scripts.slo_selector.replay", return_value=expected):
            actual = run_candidate(candidate, trace, "screen", args)
        self.assertEqual(actual.peak_gpu_mib, 1234)

    def test_launcher_reports_early_process_exit(self):
        process = SimpleNamespace(poll=lambda: 1, returncode=1)
        with self.assertRaisesRegex(RuntimeError, "exited with code 1"):
            _wait_for_server("127.0.0.1", 1, timeout_s=10, process=process)


if __name__ == "__main__":
    unittest.main()
