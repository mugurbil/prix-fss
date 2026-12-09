#!/usr/bin/env python3

# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Device placement of local MPC parties (`prix.runtime.launcher._plan_devices`):
one
TPU chip per party on TPU VMs, CPU for parties without a chip and for dealer
processes.

TPU hosts are simulated with PRIX_TPU_CHIPS; only the planning is checked here
(no TPU is initialized). The end-to-end tests run real parties on CPU.
"""

import os
import unittest
from unittest import mock

import prix
from prix.runtime import launcher


class TestPlanDevices(unittest.TestCase):
    def test_no_tpu_makes_no_env_changes(self):
        with mock.patch.dict(os.environ, {"PRIX_TPU_CHIPS": "0"}):
            self.assertIsNone(launcher._plan_devices(None, 2))
            self.assertIsNone(launcher._plan_devices("cuda:0", 2))
            with self.assertRaises(RuntimeError):
                launcher._plan_devices("tpu", 2)

    def test_one_chip_per_party(self):
        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "4", "JAX_PLATFORMS": ""}
        ):
            plan, helper_env = launcher._plan_devices(None, 2)
        self.assertEqual(
            [d for d, _ in plan], ["tpu:0", "tpu:0"]
        )  # visible index inside each process
        self.assertEqual([e["TPU_VISIBLE_CHIPS"] for _, e in plan], ["0", "1"])
        ports = [e["TPU_PROCESS_PORT"] for _, e in plan]
        self.assertEqual(len(set(ports)), 2)
        for _, e in plan:
            self.assertEqual(e["JAX_PLATFORMS"], "tpu,cpu")
            self.assertEqual(e["TPU_CHIPS_PER_PROCESS_BOUNDS"], "1,1,1")
            self.assertEqual(e["ALLOW_MULTIPLE_LIBTPU_LOAD"], "1")
        self.assertEqual(
            helper_env, {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""}
        )  # dealer never takes a chip

    def test_fewer_chips_than_parties(self):
        with mock.patch.dict(os.environ, {"PRIX_TPU_CHIPS": "1"}):
            plan, _ = launcher._plan_devices("tpu", 3)
        self.assertEqual([d for d, _ in plan], ["tpu:0", "cpu", "cpu"])
        self.assertEqual(
            plan[1][1], {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""}
        )

    def test_explicit_lists(self):
        plan, _ = launcher._plan_devices(["cpu", "tpu:3"], 2)
        self.assertEqual(
            plan[0], ("cpu", {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""})
        )
        self.assertEqual(plan[1][1]["TPU_VISIBLE_CHIPS"], "3")
        plan, _ = launcher._plan_devices(
            ["tpu:0", "tpu"], 2
        )  # bare "tpu" takes the next free chip
        self.assertEqual([e["TPU_VISIBLE_CHIPS"] for _, e in plan], ["0", "1"])
        with self.assertRaises(ValueError):
            launcher._plan_devices(["tpu:1", "tpu:1"], 2)
        with self.assertRaises(ValueError):
            launcher._plan_devices(["cpu"], 2)
        with self.assertRaises(ValueError):
            launcher._plan_devices(["cpu", "gpu"], 2)

    def test_jax_platforms_cpu_disables_auto_tpu(self):
        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "4", "JAX_PLATFORMS": "cpu"}
        ):
            self.assertIsNone(launcher._plan_devices(None, 2))

    def test_force_cpu(self):
        plan, helper_env = launcher._plan_devices("cpu", 2)
        self.assertEqual(
            plan, [("cpu", {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""})] * 2
        )
        self.assertEqual(
            helper_env, {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""}
        )

    def test_cuda_auto_and_list_placement(self):
        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_CUDA_DEVICES": "0,1"}
        ):
            plan, helper_env = launcher._plan_devices("cuda", 2)
        self.assertEqual([d for d, _ in plan], ["cuda:0", "cuda:0"])
        self.assertEqual(
            [e["CUDA_VISIBLE_DEVICES"] for _, e in plan], ["0", "1"]
        )
        self.assertEqual(
            [e["JAX_PLATFORMS"] for _, e in plan], ["cuda,cpu", "cuda,cpu"]
        )
        self.assertEqual(
            helper_env, {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""}
        )

        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_CUDA_DEVICES": "0"}
        ):
            self.assertIsNone(launcher._plan_devices("cuda", 2))
        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_CUDA_DEVICES": ""}
        ):
            self.assertIsNone(launcher._plan_devices("cuda", 2))

        with mock.patch.dict(
            os.environ, {"CUDA_VISIBLE_DEVICES": "-1, 3, 5, NoDevFiles"}
        ):
            os.environ.pop("PRIX_CUDA_DEVICES", None)
            self.assertEqual(launcher._visible_cuda_devices(), ["3", "5"])

        plan, _ = launcher._plan_devices(["cuda:2", "cuda:3"], 2)
        self.assertEqual([d for d, _ in plan], ["cuda:0", "cuda:0"])
        self.assertEqual(
            [e["CUDA_VISIBLE_DEVICES"] for _, e in plan], ["2", "3"]
        )

        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_CUDA_DEVICES": "0,2,3"}
        ):
            plan, _ = launcher._plan_devices(["cuda:2", "cuda"], 2)
        self.assertEqual(
            [e["CUDA_VISIBLE_DEVICES"] for _, e in plan], ["2", "0"]
        )

        plan, _ = launcher._plan_devices(["cuda:0", "cpu"], 2)
        self.assertEqual([d for d, _ in plan], ["cuda:0", "cpu"])
        self.assertEqual(
            plan[1], ("cpu", {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""})
        )

        with self.assertRaises(ValueError):
            launcher._plan_devices(["cuda:1", "cuda:1"], 2)
        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_CUDA_DEVICES": "0"}
        ):
            with self.assertRaises(ValueError):
                launcher._plan_devices(["cuda:0", "cuda"], 2)

    def test_rocm_auto_and_list_placement(self):
        import tempfile

        from prix import encoder

        with mock.patch.dict(
            os.environ,
            {
                "PRIX_TPU_CHIPS": "0",
                "PRIX_ROCM_DEVICES": "0,1",
                "XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async",
            },
        ):
            plan, helper_env = launcher._plan_devices("rocm", 2)
        self.assertEqual([d for d, _ in plan], ["rocm:0", "rocm:0"])
        self.assertEqual(
            [e["ROCR_VISIBLE_DEVICES"] for _, e in plan], ["0", "1"]
        )
        self.assertEqual(
            [e["HIP_VISIBLE_DEVICES"] for _, e in plan], [None, None]
        )
        self.assertEqual(
            [e["JAX_PLATFORMS"] for _, e in plan], ["rocm,cpu", "rocm,cpu"]
        )
        self.assertEqual(
            [e["XLA_PYTHON_CLIENT_ALLOCATOR"] for _, e in plan],
            ["default", "default"],
        )
        self.assertEqual(
            helper_env, {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""}
        )

        # Preserve explicit non-CUDA user allocator (e.g. "platform").
        with mock.patch.dict(
            os.environ,
            {
                "PRIX_TPU_CHIPS": "0",
                "PRIX_ROCM_DEVICES": "0,1",
                "XLA_PYTHON_CLIENT_ALLOCATOR": "platform",
            },
        ):
            plan_plat, _ = launcher._plan_devices("rocm", 2)
        self.assertTrue(
            all("XLA_PYTHON_CLIENT_ALLOCATOR" not in e for _, e in plan_plat)
        )

        # Single-GPU and empty hosts fall back to None (shared GPU).
        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_ROCM_DEVICES": "0"}
        ):
            self.assertIsNone(launcher._plan_devices("rocm", 2))
        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_ROCM_DEVICES": ""}
        ):
            self.assertIsNone(launcher._plan_devices("rocm", 2))

        with mock.patch.dict(
            os.environ, {"ROCR_VISIBLE_DEVICES": "-1, 2, 4, NoDevFiles"}
        ):
            os.environ.pop("PRIX_ROCM_DEVICES", None)
            self.assertEqual(launcher._visible_rocm_devices(), ["2", "4"])

        with mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "1, 3"}):
            os.environ.pop("PRIX_ROCM_DEVICES", None)
            os.environ.pop("ROCR_VISIBLE_DEVICES", None)
            self.assertEqual(launcher._visible_rocm_devices(), ["1", "3"])

        # KFD sysfs topology counts only nodes with gpu_id > 0 (skips CPU).
        with tempfile.TemporaryDirectory() as tmp:
            for idx, gpu_id in ((0, "0"), (1, "52011"), (2, "52012")):
                nd = os.path.join(tmp, str(idx))
                os.makedirs(nd)
                with open(os.path.join(nd, "gpu_id"), "w") as f:
                    f.write(f"{gpu_id}\n")
            fake_nodes = [os.path.join(tmp, str(i)) for i in range(3)]
            with (
                mock.patch.dict(os.environ, {}, clear=False),
                mock.patch.object(
                    launcher.glob, "glob", return_value=fake_nodes
                ),
            ):
                os.environ.pop("PRIX_ROCM_DEVICES", None)
                os.environ.pop("ROCR_VISIBLE_DEVICES", None)
                os.environ.pop("HIP_VISIBLE_DEVICES", None)
                self.assertEqual(launcher._visible_rocm_devices(), ["0", "1"])

        plan, _ = launcher._plan_devices(["rocm:2", "rocm:3"], 2)
        self.assertEqual([d for d, _ in plan], ["rocm:0", "rocm:0"])
        self.assertEqual(
            [e["ROCR_VISIBLE_DEVICES"] for _, e in plan], ["2", "3"]
        )

        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_ROCM_DEVICES": "0,2,3"}
        ):
            plan, _ = launcher._plan_devices(["rocm:2", "rocm"], 2)
        self.assertEqual(
            [e["ROCR_VISIBLE_DEVICES"] for _, e in plan], ["2", "0"]
        )

        plan, _ = launcher._plan_devices(["rocm:0", "cpu"], 2)
        self.assertEqual([d for d, _ in plan], ["rocm:0", "cpu"])
        self.assertEqual(
            plan[1], ("cpu", {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""})
        )

        with self.assertRaises(ValueError):
            launcher._plan_devices(["rocm:1", "rocm:1"], 2)
        with self.assertRaises(ValueError):
            launcher._plan_devices(["rocm:", "cpu"], 2)
        with mock.patch.dict(
            os.environ, {"PRIX_TPU_CHIPS": "0", "PRIX_ROCM_DEVICES": "0"}
        ):
            with self.assertRaises(ValueError):
                launcher._plan_devices(["rocm:0", "rocm"], 2)

        # `_apply_process_env` drops keys mapped to None (HIP_VISIBLE_DEVICES).
        with mock.patch.dict(
            os.environ, {"HIP_VISIBLE_DEVICES": "0,1"}, clear=False
        ):
            launcher._apply_process_env(
                {"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": None}
            )
            self.assertEqual(os.environ.get("ROCR_VISIBLE_DEVICES"), "1")
            self.assertNotIn("HIP_VISIBLE_DEVICES", os.environ)

        # `resolve_device("rocm")` and `"rocm:<idx>"` route to JAX's "gpu".
        fake_gpus = [object(), object()]
        encoder.resolve_device.cache_clear()
        try:
            with mock.patch("jax.devices", return_value=fake_gpus) as m_devs:
                self.assertIs(encoder.resolve_device("rocm"), fake_gpus[0])
                self.assertIs(encoder.resolve_device("rocm:1"), fake_gpus[1])
                m_devs.assert_called_with("gpu")
        finally:
            encoder.resolve_device.cache_clear()

        # Single-GPU ROCm fallback overrides `cuda_async` and clears
        # `HIP_VISIBLE_DEVICES` when `ROCR_VISIBLE_DEVICES` is set.
        with mock.patch.dict(
            os.environ,
            {
                "PRIX_ROCM_DEVICES": "0",
                "ROCR_VISIBLE_DEVICES": "0",
                "HIP_VISIBLE_DEVICES": "0",
                "XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async",
            },
            clear=False,
        ):
            self.assertIsNone(launcher._plan_devices("rocm", 2))
            self.assertEqual(prix._default_xla_allocator("rocm"), "default")
            # Inspect the fallback proc_env passed to each party process.
            spawned = []
            fake_ctx = mock.MagicMock()
            fake_ctx.Pipe.side_effect = lambda duplex=True: (
                mock.MagicMock(),
                mock.MagicMock(),
            )

            def _record_process(*args, **kwargs):
                spawned.append(kwargs)
                return mock.MagicMock()

            fake_ctx.Process.side_effect = _record_process

            with (
                mock.patch.object(
                    launcher, "_resolve_start_method", return_value="fork"
                ),
                mock.patch.object(
                    launcher.multiprocessing,
                    "get_context",
                    return_value=fake_ctx,
                ),
            ):
                launcher.MultiProcessLauncher(
                    2, lambda: None, device="rocm", transport="tcp"
                )
            party_envs = [
                p["kwargs"]["proc_env"]
                for p in spawned
                if str(p.get("name", "")).startswith("process ")
            ]
            self.assertEqual(len(party_envs), 2)
            for p_env in party_envs:
                self.assertEqual(p_env["JAX_PLATFORMS"], "rocm,cpu")
                self.assertEqual(
                    p_env["XLA_PYTHON_CLIENT_ALLOCATOR"], "default"
                )
                self.assertIn("HIP_VISIBLE_DEVICES", p_env)
                self.assertIsNone(p_env["HIP_VISIBLE_DEVICES"])

        # Provenance AMD ROCm GPU name & slug detection (amd-smi and rocm-smi).
        import sys

        bench_dir = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "benchmarks")
        )
        added_bench_dir = bench_dir not in sys.path
        if added_bench_dir:
            sys.path.insert(0, bench_dir)
        try:
            import provenance
        finally:
            if added_bench_dir and bench_dir in sys.path:
                sys.path.remove(bench_dir)

        amd_json = (
            '{"gpu_data": [{"asic": {"market_name": "AMD Instinct MI300X"}}]}'
        )
        fake_ok = mock.Mock(returncode=0, stdout=amd_json)
        with mock.patch.object(
            provenance.subprocess, "run", return_value=fake_ok
        ):
            self.assertEqual(
                provenance.gpu_model("rocm"), "AMD Instinct MI300X"
            )
            self.assertEqual(provenance.gpu_slug("rocm"), "amd_instinct_mi300x")

        rocm_csv = (
            "device,Card series,Card model\ncard0,AMD Instinct MI250X,0x7408\n"
        )

        def _rocm_fallback(cmd, **_kw):
            if cmd[0] == "amd-smi":
                raise FileNotFoundError
            return mock.Mock(returncode=0, stdout=rocm_csv)

        with mock.patch.object(
            provenance.subprocess, "run", side_effect=_rocm_fallback
        ):
            self.assertEqual(
                provenance.gpu_model("rocm"), "AMD Instinct MI250X"
            )
            self.assertEqual(provenance.gpu_slug("rocm"), "amd_instinct_mi250x")


def _backend_and_sum():
    import jax

    x = prix.array([1.0, 2.0, 3.0], src=0)
    y = prix.array([0.5, 0.5, 0.5], src=1)
    return (
        jax.default_backend(),
        os.environ.get("JAX_PLATFORMS"),
        float((x * y).reconstruct().sum()),
    )


def _numpy_input_device():
    import numpy as np

    return [
        prix.array(np.ones(3, dtype=np.float32), src=r).device for r in range(2)
    ]


class TestLaunchWithDevices(unittest.TestCase):
    def test_numpy_inputs_use_default_device(self):
        # NumPy >= 2 arrays expose `.device == "cpu"`; inheriting it would pin
        # numpy-sourced shares to the CPU on TPU / GPU parties (and fail on a
        # TPU-only JAX).
        self.assertEqual(
            prix.run(_numpy_input_device, world_size=2), [None, None]
        )

    def test_device_cpu_and_list(self):
        for device in ("cpu", ["cpu", "cpu"]):
            backend, platforms, total = prix.run(
                _backend_and_sum, world_size=2, device=device
            )
            self.assertEqual((backend, platforms), ("cpu", "cpu"))
            self.assertAlmostEqual(total, 3.0, places=3)

    def test_device_cpu_with_dealer(self):
        cfg = prix.cfg
        old = cfg.mpc.dealer
        cfg.mpc.dealer = "online"
        try:
            backend, _, total = prix.run(
                _backend_and_sum, world_size=2, device="cpu"
            )
        finally:
            cfg.mpc.dealer = old
        self.assertEqual(backend, "cpu")
        self.assertAlmostEqual(total, 3.0, places=3)


def _close_launcher_pipes(mpc_launcher):
    for pipe in (mpc_launcher._result_recv, mpc_launcher._result_send):
        pipe.close()
    for r_conn, w_conn in mpc_launcher._error_pipes.values():
        r_conn.close()
        w_conn.close()
    for q in mpc_launcher._ipc_refs[0]:
        q.close()


class TestHelperPlacement(unittest.TestCase):
    def test_helper_env_defaults_and_override(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PRIX_HELPER_PLATFORMS", None)
            self.assertEqual(
                launcher._default_helper_env(),
                {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""},
            )
        with mock.patch.dict(os.environ, {"PRIX_HELPER_PLATFORMS": "cuda,cpu"}):
            self.assertEqual(
                launcher._default_helper_env(), {"JAX_PLATFORMS": "cuda,cpu"}
            )

    def test_cuda_launcher_pins_helpers_to_cpu_without_tpu_plan(self):
        with mock.patch.dict(os.environ, {"PRIX_TPU_CHIPS": "0"}):
            for dev in ("cuda:0", "rocm:0"):
                mpc_launcher = launcher.MultiProcessLauncher(
                    2, _backend_and_sum, device=dev
                )
                try:
                    self.assertIsNone(mpc_launcher.devices)
                    self.assertEqual(
                        mpc_launcher.helper_env,
                        {"JAX_PLATFORMS": "cpu", "PRIX_DEVICE": ""},
                    )
                finally:
                    _close_launcher_pipes(mpc_launcher)

    def test_multichip_tpu_and_cuda_slices_and_tpu_allocator(self):
        import prix

        self.assertEqual(prix._default_xla_allocator("tpu"), "default")
        self.assertEqual(
            prix._default_xla_allocator(["tpu:0", "cpu"]), "default"
        )

        plan_tpu, _ = launcher._plan_devices(["tpu:0,1", "tpu:2,3"], 2)
        self.assertEqual(
            [e["TPU_VISIBLE_CHIPS"] for _, e in plan_tpu], ["0,1", "2,3"]
        )
        self.assertEqual(
            [e["TPU_CHIPS_PER_PROCESS_BOUNDS"] for _, e in plan_tpu],
            ["2,1,1", "2,1,1"],
        )
        with self.assertRaises(ValueError):
            launcher._plan_devices(["tpu:0,1", "tpu:1,2"], 2)

        plan_gpu, _ = launcher._plan_devices(["cuda:0,1", "cuda:2,3"], 2)
        self.assertEqual(
            [e["CUDA_VISIBLE_DEVICES"] for _, e in plan_gpu], ["0,1", "2,3"]
        )
        with self.assertRaises(ValueError):
            launcher._plan_devices(["cuda:0,1", "cuda:1,2"], 2)

    def test_tpu_allocator_vfio_vendor_and_multi_gpu_pinning(self):
        import tempfile
        from types import SimpleNamespace

        # `_tpu_chip_env` overrides `cuda_async` to `"default"` while keeping
        # explicit non-CUDA user choices such as `"platform"`.
        with mock.patch.dict(
            os.environ, {"XLA_PYTHON_CLIENT_ALLOCATOR": "cuda_async"}
        ):
            tpu_env = launcher._tpu_chip_env(0, 8476)
            self.assertEqual(
                tpu_env.get("XLA_PYTHON_CLIENT_ALLOCATOR"), "default"
            )
        with mock.patch.dict(
            os.environ, {"XLA_PYTHON_CLIENT_ALLOCATOR": "platform"}
        ):
            tpu_env_plat = launcher._tpu_chip_env(0, 8476)
            self.assertNotIn("XLA_PYTHON_CLIENT_ALLOCATOR", tpu_env_plat)

        # `_vfio_tpu_chip_count` counts only Google TPU vendor (0x1ae0) IOMMU
        # groups and ignores non-TPU VFIO devices (e.g. NICs / NVIDIA GPUs).
        with tempfile.TemporaryDirectory() as tmp:
            vfio_paths = [os.path.join(tmp, "0"), os.path.join(tmp, "1")]
            v_g0 = os.path.join(tmp, "v0")
            v_g1 = os.path.join(tmp, "v1")
            with open(v_g0, "w") as f:
                f.write("0x10de\n")  # non-TPU vendor
            with open(v_g1, "w") as f:
                f.write("0x1ae0\n")  # Google TPU vendor

            def _fake_glob(pattern):
                if pattern == "/dev/vfio/*":
                    return vfio_paths
                if pattern == "/sys/kernel/iommu_groups/0/devices/*/vendor":
                    return [v_g0]
                if pattern == "/sys/kernel/iommu_groups/1/devices/*/vendor":
                    return [v_g1]
                return []

            with (
                mock.patch.object(prix.glob, "glob", side_effect=_fake_glob),
                mock.patch.object(
                    prix.os.path,
                    "isdir",
                    side_effect=lambda p: p == "/sys/kernel/iommu_groups",
                ),
                mock.patch.object(prix.os.path, "exists", return_value=False),
            ):
                self.assertEqual(prix._vfio_tpu_chip_count(), 1)
                with mock.patch.dict(
                    os.environ,
                    {"JAX_PLATFORMS": "", "PRIX_TPU_CHIPS": "0"},
                    clear=False,
                ):
                    os.environ.pop("PRIX_CUDA_DEVICES", None)
                    os.environ.pop("PRIX_ROCM_DEVICES", None)
                    self.assertEqual(prix._default_xla_allocator(), "default")

        # `multi_gpu=True` with pinned `device="cuda"` sets worker `args.device`
        # to `"cuda:0"` (matching the single visible GPU inside each process).
        spawned = []
        fake_ctx = mock.MagicMock()
        fake_ctx.Pipe.side_effect = lambda duplex=True: (
            mock.MagicMock(),
            mock.MagicMock(),
        )

        def _record(*args, **kwargs):
            spawned.append(kwargs)
            return mock.MagicMock()

        fake_ctx.Process.side_effect = _record
        with (
            mock.patch.dict(
                os.environ,
                {"PRIX_TPU_CHIPS": "0", "PRIX_CUDA_DEVICES": "0,1"},
                clear=False,
            ),
            mock.patch.object(
                launcher, "_resolve_start_method", return_value="fork"
            ),
            mock.patch.object(
                launcher.multiprocessing,
                "get_context",
                return_value=fake_ctx,
            ),
        ):
            launcher.MultiProcessLauncher(
                2,
                lambda _a: None,
                fn_args=SimpleNamespace(multi_gpu=True, device="cuda"),
                device="cuda",
                transport="tcp",
            )
        worker_args = [
            p["args"][5]
            for p in spawned
            if str(p.get("name", "")).startswith("process ")
        ]
        self.assertEqual([a.device for a in worker_args], ["cuda:0", "cuda:0"])

        # Auto-hidden `CUDA_VISIBLE_DEVICES=""` from `JAX_PLATFORMS=cpu` does
        # not mask explicit CUDA device launches.
        with (
            mock.patch.dict(
                os.environ,
                {"PRIX_TPU_CHIPS": "0", "CUDA_VISIBLE_DEVICES": ""},
                clear=False,
            ),
            mock.patch.object(prix, "_AUTO_HIDDEN_CUDA", True),
        ):
            os.environ.pop("PRIX_CUDA_DEVICES", None)
            with mock.patch.object(
                launcher.glob, "glob", return_value=["/dev/nvidia0"]
            ):
                self.assertEqual(launcher._visible_cuda_devices(), ["0"])


if __name__ == "__main__":
    unittest.main()
