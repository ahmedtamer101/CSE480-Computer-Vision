"""Targeted architecture, provenance, engine integration and evidence tests."""

from dataclasses import replace
from email.message import Message
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import ssl
import tempfile
import unittest
from unittest.mock import patch
from urllib.response import addinfourl

from milestone2.files import read_json, write_json
from milestone2.model_evidence import (ARCHITECTURES, REQUIRED, REGRESSION_CASES, ModelVerificationRun,
                                       verify_model_evidence)
from milestone2.model_weights import WeightSource, VerifiedWeight, acquire_weight, load_weight, stage_weight

try:
    import torch
    from torch import nn
    from milestone2.classification import OxfordPetClassificationDataset
    from milestone2.classification_models import ClassifierFactory, TransferSettings, create_classifier, weight_source
    from milestone2.model_inspection import inspect_model, parameter_counts
    from milestone2.model_smoke import SyntheticImages, run_smoke_step, smoke_trainer, val_preview
    from milestone2.training_checkpoints import IncompatibleCheckpoint
    from milestone2.training_config import TrainingConfig
except ImportError:
    torch = None


def fixture_source():
    payload = b"synthetic weight provenance fixture"
    digest = sha256(payload).hexdigest()
    return payload, digest, WeightSource("fixture", "Fixture.V1",
                                         f"https://download.pytorch.org/models/fixture-{digest[:8]}.pth")


def download_response(url, body=b"", *, status=200, location=None):
    headers = Message()
    if location is not None:
        headers["Location"] = location
    stream = BytesIO(body) if isinstance(body, bytes) else body
    response = addinfourl(stream, headers, url, code=status)
    response.msg = "Mock checkpoint response"
    return response


def r2_url(source):
    return f"https://download-r2.pytorch.org/models/{source.filename}"


class WeightCacheTests(unittest.TestCase):
    def test_no_implicit_download(self):
        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            with self.assertRaisesRegex(ValueError, "No verified cached weight"):
                acquire_weight(Path(work) / "cache", work, fixture_source()[2])
            fetch.assert_not_called()

    def test_authorized_fetch_persistence_and_staging(self):
        payload, digest, source = fixture_source()
        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            fetch.return_value = download_response(source.url, payload)
            cache = Path(work) / "cache"
            weight = acquire_weight(cache, work, source, allow_download=True)
            self.assertEqual(weight.sha256, digest)
            self.assertEqual(weight.provenance()["url"], source.url)
            self.assertEqual(weight.provenance()["resolved_url"], source.url)
            self.assertEqual(read_json(weight.path.parent / "provenance.json")["schema"], 2)
            self.assertEqual(acquire_weight(cache, work, source), weight)
            staged = stage_weight(cache, work, source)
            self.assertEqual(staged.path.read_bytes(), payload)
            self.assertEqual(staged.provenance(), weight.provenance())
            self.assertEqual(fetch.call_count, 1)
            request = fetch.call_args.args[1]
            context = fetch.call_args.kwargs["context"]
            self.assertEqual(request.full_url, source.url)
            self.assertEqual(request.timeout, 120)
            self.assertEqual(context.verify_mode, ssl.CERT_REQUIRED)
            self.assertTrue(context.check_hostname)

    def test_incomplete_cache_is_preserved(self):
        payload, _, source = fixture_source()
        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            cache = Path(work)
            entry = cache / source.filename
            entry.mkdir()
            (entry / source.filename).write_bytes(payload)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                acquire_weight(cache, work, source, allow_download=True)
            self.assertEqual((entry / source.filename).read_bytes(), payload)
            fetch.assert_not_called()

    def test_official_redirect_chain_keeps_path_and_records_final_url(self):
        payload, _, source = fixture_source()
        resolved = r2_url(source)
        explicit_port = f"https://download-r2.pytorch.org:443/models/{source.filename}"
        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            fetch.side_effect = [
                download_response(source.url, status=301, location=explicit_port),
                download_response(explicit_port, status=307, location=resolved),
                download_response(resolved, payload),
            ]
            weight = acquire_weight(Path(work) / "cache", work, source, allow_download=True)
            self.assertEqual([call.args[1].full_url for call in fetch.call_args_list],
                             [source.url, explicit_port, resolved])
            self.assertEqual(weight.provenance()["url"], source.url)
            self.assertEqual(weight.provenance()["resolved_url"], resolved)

    def test_rejected_redirect_is_never_requested_even_after_an_approved_hop(self):
        _, _, source = fixture_source()
        leaf = source.filename
        resolved = r2_url(source)
        for target in (
            f"http://download-r2.pytorch.org/models/{leaf}",
            f"https://download-r2.pytorch.org:444/models/{leaf}",
            f"https://user:pass@download-r2.pytorch.org/models/{leaf}",
            f"https://download-r2.pytorch.org./models/{leaf}",
            f"https://download-r2.pytorch.org.example.org/models/{leaf}",
            f"https://example.org/models/{leaf}",
            f"https://download-r2.pytorch.org/models/{leaf}?token=bad",
            f"https://download-r2.pytorch.org/models/{leaf}?",
            f"https://download-r2.pytorch.org/models/{leaf}#fragment",
            f"https://download-r2.pytorch.org/models/./{leaf}",
            f"/models/intermediate/../{leaf}",
            "https://download-r2.pytorch.org/models/different.pth",
        ):
            with (self.subTest(target=target), tempfile.TemporaryDirectory() as work,
                  patch("urllib.request.AbstractHTTPHandler.do_open") as fetch):
                fetch.side_effect = [
                    download_response(source.url, status=301, location=resolved),
                    download_response(resolved, status=308, location=target),
                ]
                cache = Path(work) / "cache"
                with self.assertRaisesRegex(ValueError, "approved HTTPS host and the original path"):
                    acquire_weight(cache, work, source, allow_download=True)
                self.assertEqual([call.args[1].full_url for call in fetch.call_args_list], [source.url, resolved])
                self.assertFalse(cache.exists())

    def test_final_response_url_is_checked_before_reading_body(self):
        _, _, source = fixture_source()
        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            fake = download_response(r2_url(source) + "?unexpected=1")
            cache = Path(work) / "cache"
            with patch.object(fake, "read", side_effect=AssertionError("Unexpected body read")):
                fetch.return_value = fake
                with self.assertRaisesRegex(ValueError, "approved HTTPS host and the original path"):
                    acquire_weight(cache, work, source, allow_download=True)
            self.assertFalse(cache.exists())

    def test_corrupt_download_does_not_publish_a_cache_entry(self):
        payload, _, source = fixture_source()
        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            fetch.return_value = download_response(source.url, b"corrupt" + payload)
            with self.assertRaisesRegex(ValueError, "TorchVision hash"):
                acquire_weight(Path(work) / "cache", work, source, allow_download=True)
            self.assertEqual(list(Path(work).iterdir()), [])

    def test_interrupted_download_leaves_no_partial_entry_and_can_retry(self):
        payload, _, source = fixture_source()

        class InterruptedBody(BytesIO):
            def read(self, size=-1):
                if self.tell():
                    raise ConnectionResetError("Synthetic transfer interruption")
                return super().read(5)

        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            fetch.side_effect = [
                download_response(source.url, InterruptedBody(payload)),
                download_response(source.url, payload),
            ]
            cache = Path(work) / "cache"
            with self.assertRaisesRegex(ConnectionResetError, "Synthetic transfer interruption"):
                acquire_weight(cache, work, source, allow_download=True)
            self.assertEqual(list(Path(work).iterdir()), [])
            weight = acquire_weight(cache, work, source, allow_download=True)
            self.assertEqual(weight.path.read_bytes(), payload)

    def test_legacy_cache_has_no_invented_resolved_url(self):
        payload, digest, source = fixture_source()
        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            cache = Path(work) / "cache"
            entry = cache / source.filename
            entry.mkdir(parents=True)
            (entry / source.filename).write_bytes(payload)
            legacy = {"schema": 1, "acquired_from": "official HTTPS", "architecture": source.architecture,
                      "enum": source.enum, "url": source.url, "size_bytes": len(payload), "sha256": digest}
            marker = entry / "provenance.json"
            write_json(marker, legacy)
            original = marker.read_bytes()
            weight = acquire_weight(cache, work, source, allow_download=True)
            self.assertIsNone(weight.resolved_url)
            self.assertNotIn("resolved_url", stage_weight(cache, work, source).provenance())
            self.assertEqual(marker.read_bytes(), original)
            fetch.assert_not_called()

    def test_new_cache_requires_an_approved_resolved_url_and_matching_digest(self):
        payload, _, source = fixture_source()
        with tempfile.TemporaryDirectory() as work, patch("urllib.request.AbstractHTTPHandler.do_open") as fetch:
            fetch.return_value = download_response(source.url, payload)
            cache = Path(work) / "cache"
            weight = acquire_weight(cache, work, source, allow_download=True)
            marker = weight.path.parent / "provenance.json"
            original = read_json(marker)
            for changed, message in (
                ({"resolved_url": None}, "Missing resolved URL"),
                ({"resolved_url": "https://example.org/models/" + source.filename}, "approved HTTPS host"),
                ({"sha256": "0" * 64}, "cache fingerprint differs"),
            ):
                with self.subTest(changed=changed):
                    marker.write_text(json.dumps(original | changed), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        acquire_weight(cache, work, source, allow_download=True)
            self.assertEqual(fetch.call_count, 1)


@unittest.skipIf(torch is None, "PyTorch and TorchVision are required")
class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_supported_architectures_and_exact_enums(self):
        self.assertEqual([weight_source(name).enum for name in ARCHITECTURES], [
            "ResNet50_Weights.IMAGENET1K_V2", "ViT_B_16_Weights.IMAGENET1K_V1",
            "EfficientNet_B0_Weights.IMAGENET1K_V1"])
        with self.assertRaisesRegex(ValueError, "Unsupported architecture"):
            weight_source("other")

    def test_checkpoint_identity_does_not_depend_on_the_download_route(self):
        source = weight_source("resnet50")
        legacy = VerifiedWeight(source, 102540417, "a" * 64, Path(source.filename))
        redirected = replace(legacy, resolved_url=r2_url(source))
        factory = ClassifierFactory("resnet50", source.enum, legacy)
        self.assertEqual(factory.architecture_id, replace(factory, verified_weight=redirected).architecture_id)

    def test_offline_initialization_is_explicit(self):
        with self.assertRaises(TypeError):
            create_classifier("efficientnet_b0")
        with patch("milestone2.classification_models.load_weight") as load:
            model = create_classifier("efficientnet_b0", weights=None)
            load.assert_not_called()
        self.assertFalse(model.provenance["pretrained_loaded"])
        self.assertIsNone(model.provenance["weight_enum"])

    def test_invalid_or_missing_pretrained_weight(self):
        with self.assertRaisesRegex(ValueError, "explicit weight enum"):
            create_classifier("resnet50", weights="DEFAULT")
        with self.assertRaisesRegex(ValueError, "verified pretrained weights"):
            create_classifier("resnet50", weights=weight_source("resnet50").enum)

    def test_corrupt_weight_rejected_before_deserialization(self):
        payload, digest, source = fixture_source()
        with tempfile.TemporaryDirectory() as work, patch("torch.load") as load:
            path = Path(work) / source.filename
            path.write_bytes(payload[:-1] + b".")
            weight = VerifiedWeight(source, len(payload), digest, path)
            with self.assertRaisesRegex(ValueError, "TorchVision hash"):
                load_weight(weight, source)
            load.assert_not_called()

    def test_input_output_shapes_and_head_replacement(self):
        image = torch.randn(1, 3, 224, 224)
        for name, width in zip(ARCHITECTURES, (2048, 768, 1280)):
            with self.subTest(name=name):
                model = create_classifier(name, weights=None)
                report = inspect_model(model, image)
                self.assertEqual(report["output_shape"], [1, 37])
                head = model.get_submodule(model.head_path)
                self.assertIsInstance(head[-1], nn.Linear)
                self.assertEqual((head[-1].in_features, head[-1].out_features), (width, 37))
                self.assertEqual(report["diagram"][-1]["inputs"], [[1, width]])

    def test_parameter_count_and_storage(self):
        model = create_classifier("resnet50", weights=None)
        counts = parameter_counts(model)
        self.assertEqual(counts, {"total": 23583845, "trainable": 15040549, "frozen": 8543296, "head": 75813,
                                  "parameter_bytes": 94335380, "buffer_bytes": 212904})

    def test_policy_roots_and_exact_parameter_selection(self):
        roots = {
            "resnet50": ("backbone.layer4", "backbone.fc"),
            "vit_b_16": ("backbone.encoder.layers.encoder_layer_11", "backbone.encoder.ln", "backbone.heads"),
            "efficientnet_b0": ("backbone.features.7", "backbone.features.8", "backbone.classifier"),
        }
        for architecture, partial in roots.items():
            for policy, expected in (("partial", partial), ("head_only", partial[-1:]), ("full", ("backbone",))):
                with self.subTest(architecture=architecture, policy=policy):
                    model = create_classifier(architecture, weights=None, transfer=TransferSettings(policy=policy))
                    actual = {name for name, param in model.named_parameters() if param.requires_grad}
                    self.assertEqual(model.trainable_roots, expected)
                    self.assertEqual(actual, {name for name, _ in model.named_parameters()
                                              if name.startswith(tuple(root + "." for root in expected))})

    def test_seeded_head_and_configurable_dropout(self):
        settings = TransferSettings(head_seed=1337, head_dropout=0.1)
        left = create_classifier("efficientnet_b0", weights=None, transfer=settings)
        right = create_classifier("efficientnet_b0", weights=None, transfer=settings)
        different = create_classifier("efficientnet_b0", weights=None, transfer=replace(settings, head_seed=1338))
        a, b, c = (model.get_submodule(model.head_path) for model in (left, right, different))
        self.assertTrue(torch.equal(a[-1].weight, b[-1].weight))
        self.assertFalse(torch.equal(a[-1].weight, c[-1].weight))
        self.assertEqual(a[0].p, 0.1)

    def test_repeated_train_keeps_frozen_bn_and_stochastic_depth_in_eval(self):
        model = create_classifier("efficientnet_b0", weights=None)
        model.eval()
        model.train()
        model.train()
        self.assertFalse(model.backbone.features[0][1].training)
        self.assertFalse(model.backbone.features[6][0].stochastic_depth.training)
        self.assertTrue(model.backbone.features[7][0].block[0][1].training)
        self.assertTrue(model.backbone.classifier[0].training)

    def test_engine_synthetic_updates_and_frozen_state(self):
        factory = ClassifierFactory("efficientnet_b0", None)
        trainer = smoke_trainer(factory, TrainingConfig(), "b" * 64, "cpu", "fp32", 2, 2)
        result = run_smoke_step(trainer)
        self.assertEqual(result["optimizer_updates"], 1)
        self.assertTrue(result["frozen_parameters_unchanged"])
        self.assertGreater(result["frozen_batchnorm_modules"], 0)
        self.assertTrue(result["frozen_batchnorm_unchanged"])
        self.assertTrue(result["validation_model_state_unchanged"])

    def test_checkpoint_factory_and_identity_compatibility(self):
        factory = ClassifierFactory("efficientnet_b0", None, transfer=TransferSettings(policy="head_only"))
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            trainer = smoke_trainer(factory, TrainingConfig(), "b" * 64, "cpu", "fp32", 2, 2)
            self.assertEqual(trainer.context["architecture"]["id"], factory.architecture_id)
            store = trainer.checkpoint_store(root / "fixture", root / "staging", trusted_project_directory=True)
            result = trainer.fit(store)
            rebuilt = smoke_trainer(factory, TrainingConfig(), "b" * 64, "cpu", "fp32", 2, 2)
            same_store = rebuilt.checkpoint_store(root / "fixture", root / "staging", trusted_project_directory=True)
            self.assertEqual(same_store.latest().reference(), result.reference())
            rebuilt.restore_best(same_store, result)
            different = replace(factory, transfer=replace(factory.transfer, head_seed=43))
            changed = smoke_trainer(different, TrainingConfig(), "b" * 64, "cpu", "fp32", 2, 2)
            changed_store = changed.checkpoint_store(root / "fixture", root / "staging", trusted_project_directory=True)
            with self.assertRaises(IncompatibleCheckpoint):
                changed_store.latest()

    def test_architecture_hooks_and_modes_restored_on_failure(self):
        model = create_classifier("resnet50", weights=None)
        before = [(len(module._forward_hooks), module.training) for module in model.modules()]
        with patch.object(model.backbone, "forward", side_effect=RuntimeError("forward failed")):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                inspect_model(model, torch.zeros(1, 3, 224, 224))
        self.assertEqual([(len(module._forward_hooks), module.training) for module in model.modules()], before)

    def test_no_test_tensor_access(self):
        with self.assertRaises(PermissionError):
            OxfordPetClassificationDataset(None, "test", None)
        with self.assertRaises(PermissionError):
            val_preview(None, SyntheticImages("test", size=1), "cpu")
        with patch("milestone2.model_smoke.SyntheticImages", return_value=SyntheticImages("test", size=1)):
            with self.assertRaises(PermissionError):
                smoke_trainer(ClassifierFactory("efficientnet_b0", None), TrainingConfig(), "b" * 64, "cpu",
                              "fp32", 1, 1)


class ModelEvidenceTests(unittest.TestCase):
    def test_premature_seal_allows_remaining_stage(self):
        with tempfile.TemporaryDirectory() as work:
            run = ModelVerificationRun(work)
            with self.assertRaisesRegex(ValueError, "regression suite"):
                run.finish()
            self.assertFalse((run.directory / "completion.json").exists())
            with run.stage("source") as report:
                report["status"] = "PASS"

    def test_failed_stage_is_preserved_and_blocks_side_effects(self):
        with tempfile.TemporaryDirectory() as work:
            run = ModelVerificationRun(work)
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with run.stage("source"):
                    raise RuntimeError("interrupted")
            self.assertTrue((run.directory / "failure.json").is_file())
            with self.assertRaisesRegex(ValueError, "failure evidence"):
                with run.stage("dataset"):
                    self.fail("A blocked stage executed")

    def test_successful_seal_integrity_and_pre_action_guard(self):
        weight = {"sha256": "a" * 64}
        step = {"status": "PASS", "optimizer_updates": 1, "effective_batch_size": 16, "peak_allocated_bytes": 10,
                "frozen_parameters_unchanged": True, "frozen_batchnorm_unchanged": True,
                "validation_model_state_unchanged": True}
        with tempfile.TemporaryDirectory() as work:
            run = ModelVerificationRun(work)
            for name in REQUIRED:
                with run.stage(name) as report:
                    report["status"] = "PASS"
                    if name in ARCHITECTURES:
                        report.update(architecture=name, smoke_models_discarded=True, real_training_performed=False,
                                      actual_test_tensors_loaded=0, actual_test_metrics_computed=0, fp32=step,
                                      small_fp16=step, fp16_feasibility=[step],
                                      inspection={"output_shape": [1, 37],
                                                  "model": {"pretrained_loaded": True, "weight_file": weight}})
                    elif name == "regression":
                        report.update(discovered=REGRESSION_CASES, passed=REGRESSION_CASES, failures=0, errors=0,
                                      skipped=0, expected_failures=0, unexpected_successes=0)
                        (run.directory / "regression.txt").write_text("synthetic seal fixture", encoding="utf-8")
                    elif name == "weights":
                        report["verified_cache"] = dict.fromkeys(ARCHITECTURES, weight)
                    elif name == "dataset":
                        report["default_test_access_rejected"] = True
            seal = run.finish()
            self.assertEqual(verify_model_evidence(run.directory, seal["completion_sha256"]), seal)
            with self.assertRaisesRegex(ValueError, "sealed"):
                with run.stage("weights"):
                    self.fail("A sealed stage executed")
            (run.directory / "regression.txt").write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs"):
                verify_model_evidence(run.directory, seal["completion_sha256"])
