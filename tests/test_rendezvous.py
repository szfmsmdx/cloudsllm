"""Exercise the TP8 bootstrap without importing a GPU runtime."""
import os
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import MagicMock, patch


class RendezvousTest(unittest.TestCase):
    def setUp(self):
        env = dict(WORLD_SIZE="8", RANK="1", LOCAL_RANK="1")
        env_patch = patch.dict(os.environ, env, clear=True)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        self.torch = MagicMock()
        self.dist = self.torch.distributed
        self.native = MagicMock()
        self.sym = MagicMock()
        self.handle = self.sym.rendezvous.return_value
        self.handle.world_size = 8
        self.handle.multicast_ptr = 1024
        self.torch.tensor.return_value.item.return_value = 8
        self.mismatch = {}

        def gather(peers, modes):
            peers[:] = [modes] * 7 + [dict(modes, **self.mismatch)]

        self.dist.all_gather_object.side_effect = gather
        fake = {"torch": self.torch, "torch.distributed": self.dist,
                "_cloudsllm": self.native, "torch._C._distributed_c10d": MagicMock(_SymmetricMemory=self.sym)}
        module_patch = patch.dict(sys.modules, fake)
        module_patch.start()
        self.addCleanup(module_patch.stop)
        path = Path(__file__).resolve().parents[1] / "tools/network_probe.py"
        self.start = runpy.run_path(str(path))["rendezvous"]

    def test_nccl_only(self):
        os.environ.update(CLOUDSLLM_INDEX3="1", CLOUDSLLM_INDEX3_NCCL="1",
                          CLOUDSLLM_WIDE4="1", CLOUDSLLM_SCORE5="1")
        group, rank = self.start()
        self.assertEqual(rank, 1)
        self.assertIs(group, self.native.Parallel.return_value)
        self.sym.empty_strided_p2p.assert_not_called()
        group.attach_tail3.assert_not_called()

    def test_consumers(self):
        for args, mib in [({}, 0), (dict(INDEX3="1"), 142), (dict(DECODE7="1"), 142),
                          (dict(GATE7="1"), 142),
                          (dict(INDEX3="1", INDEX3_NCCL="1", TAIL3="1"), 142),
                          (dict(WIDE4="1", INDEX3="1", INDEX3_NCCL="1", LOCAL_KV4="1"), 562),
                          (dict(WIDE4="1", TAIL3="1"), 562)]:
            with self.subTest(args=args), patch.dict(os.environ, {"CLOUDSLLM_" + k: v for k, v in args.items()}):
                group, _ = self.start()
                if mib:
                    self.assertEqual(self.sym.empty_strided_p2p.call_args.args[0], (mib << 19,))
                    group.attach_tail3.assert_called_once_with(
                        self.sym.empty_strided_p2p.return_value, 1024, self.handle)
                else:
                    self.sym.empty_strided_p2p.assert_not_called()
                self.sym.reset_mock()
                group.reset_mock()

    def test_disagree_before_native_init(self):
        for key in ("INDEX3_NCCL", "TAIL3", "PEER_MIB", "WIDE4", "SHARED5", "PIPE6", "SCORE5",
                    "SCORE5_AUDIT", "ROUTER3_AUDIT", "LATENT4_IMPL",
                    "FRONT6", "FRONT6_AUDIT", "FI_BASELINE6", "KV6", "KV6_AUDIT",
                    "ROUTER7", "ROUTER7_AUDIT", "MX7", "DECODE7", "DECODE7_AUDIT", "POST7", "ENTRY7",
                    "STRIPE7", "TRIM7", "HIGH_GRAPH7", "GATE7", "ROUTER_TC7"):
            self.mismatch = {key: "1"}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "CLOUDSLLM_" + key):
                self.start()
        self.native.Parallel.assert_not_called()
        self.sym.rendezvous.assert_not_called()

    def test_decode_only_falls_back_together(self):
        os.environ["CLOUDSLLM_DECODE7"] = "1"
        self.torch.tensor.return_value.item.return_value = 7
        group, _ = self.start()
        self.dist.all_reduce.assert_called_once()
        group.attach_tail3.assert_not_called()

    def test_peer_without_multicast(self):
        os.environ["CLOUDSLLM_DECODE7"] = "1"
        os.environ["CLOUDSLLM_TAIL3"] = "1"
        self.torch.tensor.return_value.item.return_value = 7
        with self.assertRaisesRegex(RuntimeError, "NVLS"):
            self.start()
        self.dist.all_reduce.assert_called_once()
        self.native.Parallel.return_value.attach_tail3.assert_not_called()
