import argparse
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


requires_torch = unittest.skipUnless(has_module("torch"), "requires optional torch dependency")


class RestoredStructureTests(unittest.TestCase):
    def test_transunet_training_scaffold_files_are_present(self):
        expected = [
            "train.py",
            "test.py",
            "trainer.py",
            "utils.py",
            "networks/vit_seg_modeling.py",
            "networks/vnet_slice.py",
            "networks/vit_seg_configs.py",
            "networks/vit_seg_modeling_resnet_skip.py",
            "datasets/dataset_synapse.py",
            "datasets/dataset_mydataset.py",
            "scripts/train_vnet_baseline.py",
            "scripts/evaluate_vnet_baseline.py",
            "licenses/TransUNet-LICENSE",
        ]

        missing = [relative for relative in expected if not (ROOT / relative).exists()]

        self.assertEqual(missing, [])

    def test_recovered_train_entry_supports_dry_run_without_torch(self):
        result = subprocess.run(
            [sys.executable, "train.py", "--dry_run", "--dataset", "MyDataset"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("Dry run complete", result.stdout)
        self.assertIn("snapshot_path", result.stdout)

    def test_pretrained_model_download_tool_exposes_reproducible_defaults(self):
        result = subprocess.run(
            [sys.executable, "scripts/download_pretrained_vit.py", "--help"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("R50+ViT-B_16", result.stdout)
        self.assertIn("--check-only", result.stdout)
        self.assertIn("--sha256", result.stdout)

    def test_model_smoke_tool_documents_dataset_and_model_inputs(self):
        result = subprocess.run(
            [sys.executable, "scripts/smoke_model_forward.py", "--help"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("--dataset-root", result.stdout)
        self.assertIn("--model-path", result.stdout)
        self.assertIn("--sample", result.stdout)

    @requires_torch
    def test_pretrained_weight_keys_use_posix_separators_on_windows(self):
        from networks import vit_seg_modeling
        from networks import vit_seg_modeling_resnet_skip

        transformer_key = vit_seg_modeling.pjoin("Transformer", "encoderblock_0", "query", "kernel")
        resnet_key = vit_seg_modeling_resnet_skip.pjoin("block1", "unit1", "conv1/kernel")

        self.assertEqual(transformer_key, "Transformer/encoderblock_0/query/kernel")
        self.assertEqual(resnet_key, "block1/unit1/conv1/kernel")

    def test_train_entry_accepts_pretrained_path_override(self):
        result = subprocess.run(
            [
                sys.executable,
                "train.py",
                "--dry_run",
                "--dataset",
                "MyDataset",
                "--pretrained_path",
                "work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("pretrained_path: work/models/vit_checkpoint/imagenet21k/R50+ViT-B_16.npz", result.stdout)

    def test_train_entry_exposes_bounded_click_training_options(self):
        result = subprocess.run(
            [sys.executable, "train.py", "--help"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("--device", result.stdout)
        self.assertIn("--snapshot_path", result.stdout)
        self.assertIn("--max_train_steps", result.stdout)
        self.assertIn("--num_workers", result.stdout)
        self.assertIn("--checkpoint_interval", result.stdout)
        self.assertIn("--progress_interval", result.stdout)
        self.assertIn("--model_variant", result.stdout)
        self.assertIn("transunet_eca", result.stdout)
        self.assertIn("transunet_attention_skip_focal", result.stdout)

    def test_train_entry_accepts_bounded_cuda_dry_run_options(self):
        result = subprocess.run(
            [
                sys.executable,
                "train.py",
                "--dry_run",
                "--dataset",
                "OfficialSynapse",
                "--device",
                "cuda",
                "--max_train_steps",
                "2",
                "--num_workers",
                "0",
                "--progress_interval",
                "5",
                "--snapshot_path",
                "work/training_runs/quick",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("device: cuda", result.stdout)
        self.assertIn("max_train_steps: 2", result.stdout)
        self.assertIn("num_workers: 0", result.stdout)
        self.assertIn("progress_interval: 5", result.stdout)
        self.assertIn("snapshot_path: work/training_runs/quick", result.stdout)

    def test_train_entry_accepts_train_slice_limit(self):
        result = subprocess.run(
            [
                sys.executable,
                "train.py",
                "--dry_run",
                "--dataset",
                "OfficialSynapse",
                "--root_path",
                "../../work/datasets/TransUNetDrive/prepared",
                "--list_dir",
                "../../work/datasets/TransUNetDrive/prepared/lists",
                "--train_slice_limit",
                "1000",
                "--max_epochs",
                "50",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("train_slice_limit: 1000", result.stdout)
        self.assertIn("max_train_steps: 0", result.stdout)

    def test_train_entry_accepts_thesis_eca_variant_dry_run(self):
        result = subprocess.run(
            [
                sys.executable,
                "train.py",
                "--dry_run",
                "--dataset",
                "OfficialSynapse",
                "--root_path",
                "../../work/datasets/TransUNetDrive/prepared",
                "--list_dir",
                "../../work/datasets/TransUNetDrive/prepared/lists",
                "--model_variant",
                "transunet_eca",
                "--train_slice_limit",
                "1000",
                "--max_epochs",
                "50",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("model_variant: transunet_eca", result.stdout)
        self.assertIn("effective_loss: ce_dice", result.stdout)
        self.assertIn("ECA-TransUNet_R50", result.stdout)

    @requires_torch
    def test_thesis_attention_modules_keep_decoder_shapes(self):
        import torch
        from networks.vit_seg_modeling import AttentionGate, ECABlock, SEBlock

        decoder = torch.randn(2, 32, 16, 16)
        skip = torch.randn(2, 16, 16, 16)

        self.assertEqual(SEBlock(32)(decoder).shape, decoder.shape)
        self.assertEqual(ECABlock(32)(decoder).shape, decoder.shape)
        self.assertEqual(AttentionGate(gate_channels=32, skip_channels=16)(decoder, skip).shape, skip.shape)

    @requires_torch
    def test_vnet_baseline_entry_accepts_1000_slice_dry_run(self):
        result = subprocess.run(
            [
                sys.executable,
                "scripts/train_vnet_baseline.py",
                "--dry-run",
                "--dataset-root",
                "../../work/datasets/TransUNetDrive/prepared",
                "--list-dir",
                "../../work/datasets/TransUNetDrive/prepared/lists",
                "--train-slice-limit",
                "1000",
                "--max-epochs",
                "50",
                "--device",
                "cpu",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("model: vnet_baseline", result.stdout)
        self.assertIn("train_slice_limit: 1000", result.stdout)
        self.assertIn("max_epochs: 50", result.stdout)

    @requires_torch
    def test_vnet_baseline_model_module_matches_saved_checkpoint_shape(self):
        import torch
        from networks.vnet_slice import VNetSliceBaseline

        model = VNetSliceBaseline(num_classes=9)
        output = model(torch.randn(1, 1, 32, 32))

        self.assertEqual(tuple(output.shape), (1, 9, 32, 32))
        self.assertIn("enc1.block.0.weight", model.state_dict())
        self.assertIn("head.weight", model.state_dict())

    @requires_torch
    def test_vnet_evaluation_entry_accepts_completed_checkpoint_dry_run(self):
        result = subprocess.run(
            [
                sys.executable,
                "scripts/evaluate_vnet_baseline.py",
                "--dry-run",
                "--volume-path",
                "../../work/datasets/TransUNetDrive/prepared",
                "--list-dir",
                "../../work/datasets/TransUNetDrive/prepared/lists",
                "--snapshot-path",
                "../../work/training_runs/vnet_baseline_official_synapse_configured",
                "--num-classes",
                "9",
                "--device",
                "cpu",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("model: vnet_baseline", result.stdout)
        self.assertIn("case_count: 12", result.stdout)
        self.assertIn("checkpoint_path:", result.stdout)

    @requires_torch
    def test_vnet_baseline_can_train_one_small_cpu_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/train_vnet_baseline.py",
                    "--dataset-root",
                    "../../work/datasets/TransUNetDrive/prepared",
                    "--list-dir",
                    "../../work/datasets/TransUNetDrive/prepared/lists",
                    "--train-slice-limit",
                    "1",
                    "--max-epochs",
                    "1",
                    "--img-size",
                    "32",
                    "--device",
                    "cpu",
                    "--snapshot-path",
                    tmpdir,
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )

            self.assertIn("iteration 1 : loss :", result.stdout)
            self.assertTrue((Path(tmpdir) / "epoch_0.pth").exists())

    def test_inference_entry_accepts_checkpoint_and_metrics_output(self):
        result = subprocess.run(
            [
                sys.executable,
                "test.py",
                "--dry_run",
                "--dataset",
                "OfficialSynapse",
                "--volume_path",
                "work/datasets/TransUNetDrive/prepared",
                "--list_dir",
                "work/datasets/TransUNetDrive/prepared/lists",
                "--num_classes",
                "9",
                "--max_epochs",
                "50",
                "--batch_size",
                "1",
                "--base_lr",
                "0.001",
                "--seed",
                "2026",
                "--snapshot_path",
                "work/training_runs/full",
                "--metrics_output",
                "work/evaluation/final_metrics.json",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("snapshot_path: work/training_runs/full", result.stdout)
        self.assertIn("metrics_output: work/evaluation/final_metrics.json", result.stdout)
        self.assertIn("args.num_classes: 9", result.stdout)

    def test_inference_entry_accepts_thesis_model_variant_dry_run(self):
        result = subprocess.run(
            [
                sys.executable,
                "test.py",
                "--dry_run",
                "--dataset",
                "OfficialSynapse",
                "--volume_path",
                "../../work/datasets/TransUNetDrive/prepared",
                "--list_dir",
                "../../work/datasets/TransUNetDrive/prepared/lists",
                "--num_classes",
                "9",
                "--snapshot_path",
                "../../work/training_runs/transunet_eca_official_synapse_configured",
                "--model_variant",
                "transunet_eca",
                "--metrics_output",
                "../../work/evaluation_runs/transunet_eca_official_synapse_configured/transunet_eca_validation_metrics.json",
            ],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )

        self.assertIn("model_variant: transunet_eca", result.stdout)
        self.assertIn("model_label: ECA-TransUNet_R50", result.stdout)
        self.assertIn("transunet_eca_validation_metrics.json", result.stdout)

    @requires_torch
    def test_real_training_entry_accepts_read_only_npz_weights(self):
        import numpy as np
        import train

        class ReadOnlyWeights:
            def __getitem__(self, key):
                if key == "embedding/kernel":
                    return np.zeros((1, 1, 1, 1), dtype=np.float32)
                raise KeyError(key)

            def __setitem__(self, key, value):
                raise TypeError("NpzFile object does not support item assignment")

        class FakeNet:
            def __init__(self):
                self.loaded_weights = None

            def to(self, device):
                self.device = str(device)
                return self

            def load_from(self, weights):
                self.loaded_weights = weights

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            weights_path = tmp / "R50+ViT-B_16.npz"
            weights_path.write_bytes(b"fake")
            snapshot_path = tmp / "quick-train"
            weights = ReadOnlyWeights()
            fake_net = FakeNet()
            config = SimpleNamespace(pretrained_path=str(weights_path), patches=SimpleNamespace(grid=None))
            args = argparse.Namespace(
                deterministic=1,
                seed=2026,
                device="cpu",
                vit_name="R50-ViT-B_16",
                img_size=224,
                vit_patches_size=16,
                num_classes=9,
                n_skip=3,
            )

            with mock.patch("numpy.load", return_value=weights), \
                mock.patch("networks.vit_seg_modeling.CONFIGS", {"R50-ViT-B_16": config}), \
                mock.patch("networks.vit_seg_modeling.VisionTransformer", return_value=fake_net), \
                mock.patch("trainer.trainer_synapse") as trainer_synapse:
                train._run_training(args, str(snapshot_path), str(weights_path))

            self.assertIs(fake_net.loaded_weights, weights)
            trainer_synapse.assert_called_once_with(args, fake_net, str(snapshot_path))


if __name__ == "__main__":
    unittest.main()
