"""Architecture diagrams: headless rendering, non-empty files, layout checks and parameter counts from code."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

try:  # Matplotlib, PyTorch and TorchVision must all import (an installed but broken one is skipped too).
    import torch
    from torch import nn
    from torchvision import models

    from milestone2 import report_diagrams as rd
    from milestone2.classification_models import create_classifier
    from milestone2.instance_models import build_maskrcnn
    from milestone2.search_training import build_search_model
    from milestone2.segmentation_models import build_unet
    AVAILABLE = True
except ImportError:
    AVAILABLE = False


SOURCE = Path(__file__).resolve().parents[2]


def counts(model):
    return (sum(p.numel() for p in model.parameters()),
            sum(p.numel() for p in model.parameters() if p.requires_grad))


def read_rows(relative):
    with (SOURCE / relative).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@unittest.skipUnless(AVAILABLE, "PyTorch, TorchVision and Matplotlib are required")
class DiagramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.diagrams = {diagram.name: diagram for diagram in rd.all_diagrams(SOURCE)}

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_seven_networks(self):
        self.assertEqual(set(self.diagrams), {
            "architecture_resnet50", "architecture_vit_b16", "architecture_efficientnet_b0",
            "architecture_vit_b16_tuned", "architecture_unet_resnet34", "architecture_maskrcnn_resnet50_fpn",
            "architecture_m1_vit_extractor"})

    def test_files_are_written_without_a_display(self):
        diagram = self.diagrams["architecture_resnet50"]
        with TemporaryDirectory() as folder:
            png, svg = rd.save(diagram, folder)
            self.assertEqual(png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(png.stat().st_size, 10_000)
            self.assertIn(b"<svg", svg.read_bytes()[:500])
            self.assertGreater(svg.stat().st_size, 10_000)

    def test_every_label_fits(self):
        for name, diagram in self.diagrams.items():
            with self.subTest(name):
                self.assertEqual(rd.layout_problems(rd.render(diagram)), [])

    def test_layout_check_finds_a_label_that_does_not_fit(self):
        diagram = rd.Diagram("bad", "Title", ["subtitle"], 2.0)
        diagram.boxes.append(rd.Box("tiny", 1.0, 0.5, 0.4, 0.3, "A title that is far too long for this box", [],
                                    "new"))
        self.assertTrue(any("does not fit" in problem for problem in rd.layout_problems(rd.render(diagram))))
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            rd.save(diagram, folder)
        diagram.boxes[0] = rd.Box("wide", -3.0, 0.5, 12.5, 0.3, "a label far wider than the page " * 4, [], "new")
        self.assertTrue(any("clipped" in problem for problem in rd.layout_problems(rd.render(diagram))))

    def test_counts_equal_independently_instantiated_models(self):
        chosen = SimpleNamespace(dropout=0.0, unfrozen_blocks=4)
        extractor = models.vit_b_16(weights=None)
        extractor.heads = nn.Identity()
        extractor.requires_grad_(False)
        expected = {
            "architecture_resnet50": counts(create_classifier("resnet50", weights=None)),
            "architecture_vit_b16": counts(create_classifier("vit_b_16", weights=None)),
            "architecture_efficientnet_b0": counts(create_classifier("efficientnet_b0", weights=None)),
            "architecture_vit_b16_tuned": counts(build_search_model(chosen, weights=None)),
            "architecture_unet_resnet34": counts(build_unet(weights=None)),
            "architecture_maskrcnn_resnet50_fpn": counts(build_maskrcnn(min_size=512, max_size=853, weights=None)),
            "architecture_m1_vit_extractor": counts(extractor),
        }
        for name, (total, trainable) in expected.items():
            facts = self.diagrams[name].facts
            with self.subTest(name):
                self.assertEqual((facts["total_parameters"], facts["trainable_parameters"]), (total, trainable))
                self.assertEqual(facts["frozen_parameters"], total - trainable)
                self.assertEqual(facts["pretrained_parameters"] + facts["new_parameters"], total)

    def test_counts_equal_the_saved_training_results(self):
        comparison = {row["architecture"]: row for row in read_rows(
            "results/milestone2/classification/comparison/comparison.csv") if row["architecture"]}
        for name, architecture in (("architecture_resnet50", "resnet50"), ("architecture_vit_b16", "vit_b_16"),
                                   ("architecture_efficientnet_b0", "efficientnet_b0")):
            facts = self.diagrams[name].facts
            self.assertEqual(facts["total_parameters"], int(comparison[architecture]["total_parameters"]))
            self.assertEqual(facts["trainable_parameters"], int(comparison[architecture]["trainable_parameters"]))
        chosen, = [row for row in read_rows("results/milestone2/classification_search/search_trials.csv")
                   if row["trial_id"] == "search-13"]
        self.assertEqual(self.diagrams["architecture_vit_b16_tuned"].facts["trainable_parameters"],
                         int(chosen["trainable_parameters"]))
        for name, relative in (("architecture_unet_resnet34",
                                "results/milestone2/semantic_segmentation_search/segmentation_trials.csv"),
                               ("architecture_maskrcnn_resnet50_fpn",
                                "results/milestone2/instance_segmentation_search/instance_trials.csv")):
            row = read_rows(relative)[0]
            facts = self.diagrams[name].facts
            self.assertEqual(facts["total_parameters"], int(row["total_parameters"]))
            self.assertEqual(facts["pretrained_parameters"], int(row["pretrained_parameters"]))
            self.assertEqual(facts["new_parameters"], int(row["new_parameters"]))

    def test_box_counts_add_up_and_appear_in_the_boxes(self):
        diagram = self.diagrams["architecture_vit_b16_tuned"]
        numbers = [int(line.split(" parameters")[0].replace(",", "")) for box in diagram.boxes for line in box.lines
                   if " parameters" in line and line[0].isdigit()]
        self.assertEqual(sum(numbers), diagram.facts["total_parameters"])
        self.assertEqual({box.status for box in diagram.boxes}, {"data", "frozen", "finetuned", "new"})

    def test_every_attached_head_is_new_and_everything_else_is_pretrained(self):
        for name in ("architecture_resnet50", "architecture_vit_b16", "architecture_efficientnet_b0",
                     "architecture_vit_b16_tuned"):
            boxes = {box.key: box for box in self.diagrams[name].boxes}
            with self.subTest(name):
                self.assertEqual(boxes["head"].status, "new")
                self.assertEqual({box.status for key, box in boxes.items() if key != "head"} - {"data", "none"},
                                 {"frozen", "finetuned"})
        self.assertNotIn("new", {box.status for box in self.diagrams["architecture_m1_vit_extractor"].boxes})

    def test_status_is_read_from_requires_grad(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2), nn.ReLU())
        model[0].requires_grad_(False)
        self.assertEqual(rd.status(model, ["0"]), "frozen")
        self.assertEqual(rd.status(model, ["1"]), "finetuned")
        self.assertEqual(rd.status(model, ["1"], new=True), "new")
        self.assertEqual(rd.status(model, ["2"]), "none")
        with self.assertRaises(ValueError):
            rd.status(model, ["0"], new=True)
        model[1].bias.requires_grad_(False)
        with self.assertRaises(ValueError):
            rd.status(model, ["1"])

    def test_partition_needs_every_parameter_once(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 2))
        rd.check_partition(model, [["0"], ["1"]])
        with self.assertRaises(ValueError):
            rd.check_partition(model, [["0"]])
        with self.assertRaises(ValueError):
            rd.check_partition(model, [["0"], ["0", "1"]])


if __name__ == "__main__":
    unittest.main()
