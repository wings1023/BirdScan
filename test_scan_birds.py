import csv
import io
import os
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from pathlib import Path, PureWindowsPath
from unittest.mock import Mock, patch

from experiments import evaluate_crop_pipeline as matching
from megadetector_utils import MODEL_FILENAME, MODEL_URL, official_checkpoint
from scan_birds import (
    ADDITIONAL_SCORE_THRESHOLD,
    DEFAULT_CROP_MARGIN,
    DEFAULT_DETECTION_THRESHOLD,
    DEFAULT_MIN_BBOX_AREA_RATIO,
    DEFAULT_SIZE_GATE,
    CROP_TOP_K,
    load_species,
    load_candidate_embedding_cache,
    main,
    parse_args,
    detection_meets_min_bbox_area_ratio,
    relative_file_key,
    species_display_name,
    select_crop_result,
    select_primary_and_additional,
    write_reports,
    validate_output_directory,
    validate_species_report_paths,
)


class CandidateCacheTests(unittest.TestCase):
    class FakeTensor:
        ndim = 2
        shape = (4, 2)

        def __init__(self, finite: bool = True) -> None:
            self.finite = finite

    class FakeTorch:
        def __init__(self, result=None, error: Exception | None = None) -> None:
            self.Tensor = CandidateCacheTests.FakeTensor
            self.result = result
            self.error = error

        def load(self, *_args, **_kwargs):
            if self.error:
                raise self.error
            return self.result

        @staticmethod
        def isfinite(tensor):
            return SimpleNamespace(all=lambda: SimpleNamespace(item=lambda: tensor.finite))

    def test_valid_cache_is_returned(self) -> None:
        embeddings = self.FakeTensor()
        torch = self.FakeTorch({"metadata": {"key": "value"}, "embeddings": embeddings})
        loaded, reason = load_candidate_embedding_cache(torch, Path("cache.pt"), {"key": "value"}, 2)
        self.assertIs(loaded, embeddings)
        self.assertIsNone(reason)

    def test_corrupt_or_invalid_cache_is_a_miss(self) -> None:
        for torch in (
            self.FakeTorch(error=RuntimeError("invalid pickle data")),
            self.FakeTorch({"metadata": {"key": "value"}, "embeddings": object()}),
            self.FakeTorch({"metadata": {"key": "value"}, "embeddings": self.FakeTensor(False)}),
        ):
            with self.subTest(torch=torch):
                loaded, reason = load_candidate_embedding_cache(
                    torch, Path("cache.pt"), {"key": "value"}, 2
                )
                self.assertIsNone(loaded)
                self.assertTrue(reason)

    def test_oom_while_reading_cache_is_not_hidden(self) -> None:
        for message in ("CUDA out of memory", "DefaultCPUAllocator: can't allocate memory"):
            with self.subTest(message=message):
                torch = self.FakeTorch(error=RuntimeError(message))
                with self.assertRaisesRegex(RuntimeError, "memory"):
                    load_candidate_embedding_cache(torch, Path("cache.pt"), {"key": "value"}, 2)


class OutputDirectoryTests(unittest.TestCase):
    def test_equal_nested_and_normalized_nested_paths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "photos"
            root.mkdir()
            for output in (root, root / "reports", root / "subdir" / ".." / "reports"):
                with self.subTest(output=output), self.assertRaisesRegex(ValueError, "outside the input"):
                    validate_output_directory(root, output)

    def test_output_outside_input_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "photos"
            root.mkdir()
            validate_output_directory(root, Path(directory) / "reports")

    def test_main_rejects_nested_output_before_reading_species_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            photo_dir = Path(directory) / "photos"
            photo_dir.mkdir()
            args = SimpleNamespace(photo_dir=photo_dir, output_dir=photo_dir / "reports")
            with patch("scan_birds.parse_args", return_value=args), patch("scan_birds.load_species") as load:
                self.assertEqual(main(), 2)
            load.assert_not_called()

    def test_main_protects_species_file_from_all_csv_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photos = root / "photos"
            photos.mkdir()
            original = "鸟种编号,中文名,拉丁学名,英文名称\n1,麻雀,Passer montanus,Tree Sparrow\n".encode()
            for name in ("predictions.csv", "species_summary.csv", "uncertain.csv"):
                with self.subTest(name=name):
                    table = root / name
                    table.write_bytes(original)
                    args = SimpleNamespace(photo_dir=photos, output_dir=root, species_file=table)
                    with (
                        patch("scan_birds.parse_args", return_value=args),
                        patch("scan_birds.load_species") as load,
                        patch("sys.stderr", new_callable=io.StringIO) as errors,
                    ):
                        self.assertEqual(main(), 2)
                    load.assert_not_called()
                    self.assertIn(name, errors.getvalue())
                    self.assertIn("--output-dir", errors.getvalue())
                    self.assertEqual(table.read_bytes(), original)

    def test_species_file_hard_link_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = root / "species.csv"
            table.touch()
            try:
                os.link(table, root / "species_summary.csv")
            except OSError as exc:
                self.skipTest(f"Hard links unavailable: {exc}")
            with self.assertRaisesRegex(ValueError, "would overwrite"):
                validate_species_report_paths(table, root)

    def test_independent_species_file_can_reuse_report_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = root / "reports"
            reports.mkdir()
            (reports / "species_summary.csv").touch()
            for table in (root / "species_summary.csv", reports / "species.csv"):
                table.touch()
                validate_species_report_paths(table, reports)


class LoadSpeciesTests(unittest.TestCase):
    def write_species_csv(self, directory: Path, rows: list[dict[str, str]]) -> Path:
        path = directory / "species.csv"
        fields = ["鸟种编号", "中文名", "拉丁学名", "英文名称"]
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_optional_names_may_be_blank_and_numbers_need_not_be_unique(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_species_csv(Path(directory), [
                {"鸟种编号": "A-1", "中文名": "", "拉丁学名": "Ardea alba", "英文名称": ""},
                {"鸟种编号": "A-1", "中文名": "夜鹭", "拉丁学名": "Nycticorax nycticorax", "英文名称": ""},
            ])

            species = load_species(path)

        self.assertEqual(species["Ardea alba"]["鸟种编号"], "A-1")
        self.assertEqual(species["Ardea alba"]["中文名"], "")
        self.assertEqual(species["Ardea alba"]["英文名称"], "")

    def test_number_and_latin_name_are_required(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_species_csv(Path(directory), [
                {"鸟种编号": "", "中文名": "", "拉丁学名": "Ardea alba", "英文名称": ""},
            ])
            with self.assertRaisesRegex(ValueError, "鸟种编号"):
                load_species(path)

            path = self.write_species_csv(Path(directory), [
                {"鸟种编号": "A-1", "中文名": "", "拉丁学名": "", "英文名称": ""},
            ])
            with self.assertRaisesRegex(ValueError, "拉丁学名"):
                load_species(path)

    def test_latin_name_must_be_unique(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = self.write_species_csv(Path(directory), [
                {"鸟种编号": "A-1", "中文名": "", "拉丁学名": "Ardea alba", "英文名称": ""},
                {"鸟种编号": "A-2", "中文名": "", "拉丁学名": "Ardea alba", "英文名称": ""},
            ])
            with self.assertRaisesRegex(ValueError, "Duplicate Latin name"):
                load_species(path)


class CropSelectionTests(unittest.TestCase):
    def candidate(self, score: float, area: float, name: str) -> dict:
        detection_index = int(name.rsplit("det", 1)[-1]) if "det" in name else 1
        return {"record": {"area": area, "crop_file": name, "detection_index": detection_index},
                "prediction": {"score": score, "classification": name}}

    def test_no_detection_falls_back(self) -> None:
        self.assertEqual(select_crop_result([]), (None, False))

    def test_small_bbox_uses_crop_and_large_bbox_uses_baseline(self) -> None:
        self.assertTrue(select_crop_result([self.candidate(.7, DEFAULT_SIZE_GATE, "small")])[1])
        self.assertFalse(select_crop_result([self.candidate(.9, DEFAULT_SIZE_GATE + .001, "large")])[1])

    def test_first_detection_is_primary_even_when_later_detection_scores_higher(self) -> None:
        primary, use_crop = select_crop_result([
            self.candidate(.61, .02, "det01"), self.candidate(.99, .03, "det02")
        ])
        self.assertTrue(use_crop)
        self.assertEqual(primary["record"]["crop_file"], "det01")

    def test_later_detection_cannot_replace_missing_det01(self) -> None:
        primary, use_crop = select_crop_result([self.candidate(.99, .02, "det02")])
        self.assertIsNone(primary)
        self.assertFalse(use_crop)

    def test_additional_species_require_threshold_and_are_deduplicated(self) -> None:
        candidates = [
            self.candidate(.75, .02, "primary-det1"),
            self.candidate(.8999, .02, "low-det2"),
            self.candidate(.9000, .02, "extra-det3"),
            self.candidate(.94, .02, "other-det4"),
            self.candidate(.97, .02, "extra-det5"),
            self.candidate(.97, .02, "primary-det6"),
        ]
        candidates[0]["prediction"]["classification"] = "primary"
        candidates[1]["prediction"]["classification"] = "low"
        candidates[2]["prediction"]["classification"] = "extra"
        candidates[3]["prediction"]["classification"] = "other"
        candidates[4]["prediction"]["classification"] = "extra"
        candidates[5]["prediction"]["classification"] = "primary"

        primary, use_crop, chosen, additional = select_primary_and_additional(candidates, None)

        self.assertEqual(ADDITIONAL_SCORE_THRESHOLD, .90)
        self.assertTrue(use_crop)
        self.assertEqual(primary["classification"], "primary")
        self.assertEqual(chosen["record"]["detection_index"], 1)
        self.assertEqual(
            [(item["prediction"]["classification"], item["prediction"]["score"]) for item in additional],
            [("extra", .97), ("other", .94)],
        )

    def test_missing_or_gated_primary_falls_back_to_baseline(self) -> None:
        baseline = {"classification": "baseline", "score": .8}
        primary, use_crop, selected, additional = select_primary_and_additional([], baseline)
        self.assertIs(primary, baseline)
        self.assertFalse(use_crop)
        self.assertIsNone(selected)
        self.assertEqual(additional, [])

        candidates = [
            self.candidate(.99, DEFAULT_SIZE_GATE + .001, "primary-det1"),
            self.candidate(.91, .02, "baseline-det2"),
            self.candidate(.92, .02, "additional-det3"),
        ]
        candidates[0]["prediction"]["classification"] = "crop-primary"
        candidates[1]["prediction"]["classification"] = "baseline"
        candidates[2]["prediction"]["classification"] = "additional"
        primary, use_crop, selected, additional = select_primary_and_additional(candidates, baseline)
        self.assertIs(primary, baseline)
        self.assertFalse(use_crop)
        self.assertIsNotNone(selected)
        self.assertEqual([item["prediction"]["classification"] for item in additional], ["additional"])

    def test_default_margin_and_existing_crop_thresholds(self) -> None:
        self.assertEqual(DEFAULT_CROP_MARGIN, .30)
        self.assertEqual(DEFAULT_SIZE_GATE, .08)
        self.assertEqual(DEFAULT_DETECTION_THRESHOLD, .15)
        self.assertEqual(CROP_TOP_K, 1)

    def test_min_bbox_area_ratio_skips_only_values_below_threshold(self) -> None:
        threshold = DEFAULT_MIN_BBOX_AREA_RATIO
        self.assertFalse(detection_meets_min_bbox_area_ratio(threshold - .0000001, threshold))
        self.assertTrue(detection_meets_min_bbox_area_ratio(threshold, threshold))
        self.assertTrue(detection_meets_min_bbox_area_ratio(threshold + .0000001, threshold))

    def test_species_display_name_uses_chinese_then_english_then_latin(self) -> None:
        species = {
            "latin_cn": {"中文名": "中文名", "英文名称": "English name"},
            "latin_en": {"中文名": "", "英文名称": "English name"},
            "latin_only": {"中文名": "", "英文名称": ""},
        }
        self.assertEqual(species_display_name("latin_cn", species), "中文名")
        self.assertEqual(species_display_name("latin_en", species), "English name")
        self.assertEqual(species_display_name("latin_only", species), "latin_only")

    def test_report_primary_and_additional_schema_is_stable(self) -> None:
        cases = [
            ("", "", "", 0),
            ("latin_en", ".93", "English additional", 1),
            ("latin_en|latin_only", ".93|.96", "English additional|latin_only", 2),
        ]
        for additional_latin, additional_scores, expected_additional, additional_count in cases:
            with self.subTest(additional_count=additional_count), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                photo_dir = root / "photos"
                photo_dir.mkdir()
                output_dir = root / "report"
                primary = "latin_primary"
                species = {
                    "latin_primary": {"鸟种编号": "P", "中文名": "主鸟", "拉丁学名": "latin_primary", "英文名称": "Primary"},
                    "latin_cn": {"鸟种编号": "C", "中文名": "中文展示名", "拉丁学名": "latin_cn", "英文名称": "English C"},
                    "latin_en": {"鸟种编号": "E", "中文名": "", "拉丁学名": "latin_en", "英文名称": "English additional"},
                    "latin_only": {"鸟种编号": "L", "中文名": "", "拉丁学名": "latin_only", "英文名称": ""},
                }
                write_reports(
                    output_dir, photo_dir,
                    [
                        {"file_name": str(photo_dir / "bird.jpg"), "classification": primary, "score": .8},
                        {"file_name": str(photo_dir / "bird.jpg"), "classification": "latin_en", "score": .7},
                    ],
                    species, [], 1, .5, 1.0,
                    {"species_file": 0.0, "model_load": 0.0, "candidate_text": 0.0,
                     "image_inference": 0.0, "report_writing": 0.0},
                    {"bird.jpg": {
                        "baseline_top1_species": "latin_cn",
                        "crop_top1_species": "latin_en",
                        "primary_species": primary, "primary_score": ".800000",
                        "additional_species": additional_latin,
                        "additional_scores": additional_scores,
                        "additional_count": additional_count,
                    }},
                )
                with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                with (output_dir / "species_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
                    summary = {row["拉丁学名"]: row for row in csv.DictReader(handle)}
                with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                    report_fields = csv.DictReader(handle).fieldnames
                self.assertEqual(len(rows), 1)
                self.assertNotIn("rank", report_fields)
                self.assertEqual(rows[0]["拉丁学名"], primary)
                self.assertEqual(rows[0]["primary_species"], "主鸟")
                self.assertEqual(rows[0]["baseline_top1_species"], "中文展示名")
                self.assertEqual(rows[0]["crop_top1_species"], "English additional")
                self.assertEqual(rows[0]["additional_species"], expected_additional)
                self.assertEqual(rows[0]["additional_scores"], additional_scores)
                self.assertEqual(rows[0]["additional_count"], str(additional_count))
                self.assertEqual(set(next(iter(summary.values())).keys()), {
                    "鸟种编号", "中文名", "拉丁学名", "英文名称", "primary_count",
                    "additional_count", "max_score", "best_image",
                })
                self.assertEqual(summary[primary]["primary_count"], "1")
                self.assertEqual(summary[primary]["additional_count"], "0")
                for additional in additional_latin.split("|"):
                    if additional:
                        self.assertEqual(summary[additional]["primary_count"], "0")
                        self.assertEqual(summary[additional]["additional_count"], "1")
                self.assertNotIn("topk_count", next(iter(summary.values())))

    def test_experiment_top1_reader_accepts_rankless_formal_predictions(self) -> None:
        rows = [{"file_name": "bird.jpg", "中文名": "白鹭", "score": "0.9"}]
        top1 = matching.top1_rows(rows, Path("predictions.csv"))
        self.assertEqual(len(top1), 1)
        self.assertEqual(top1[0]["file_name"], "bird.jpg")
        self.assertNotIn("rank", top1[0])

    def test_additional_order_and_failed_image_summary_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo_dir = root / "photos"
            photo_dir.mkdir()
            output_dir = root / "report"
            species = {
                latin: {"鸟种编号": latin, "中文名": latin, "拉丁学名": latin, "英文名称": latin}
                for latin in ("primary", "additional_a", "additional_b", "ghost")
            }
            write_reports(
                output_dir, photo_dir,
                [{"file_name": str(photo_dir / "success.jpg"), "classification": "primary", "score": .8}],
                species, [], 2, .5, 1.0,
                {"species_file": 0.0, "model_load": 0.0, "candidate_text": 0.0,
                 "image_inference": 0.0, "report_writing": 0.0},
                {
                    "success.jpg": {
                        "additional_species": "additional_a|additional_b",
                        "additional_scores": ".91|.92",
                        "additional_count": 2,
                    },
                    "failed.jpg": {
                        "additional_species": "ghost",
                        "additional_scores": ".99",
                        "additional_count": 1,
                    },
                },
            )

            with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                prediction = next(csv.DictReader(handle))
            with (output_dir / "species_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
                summary = {row["拉丁学名"]: row for row in csv.DictReader(handle)}

        emitted = list(zip(prediction["additional_species"].split("|"), prediction["additional_scores"].split("|")))
        self.assertEqual(emitted, [("additional_a", ".91"), ("additional_b", ".92")])
        self.assertEqual(summary["additional_a"]["additional_count"], "1")
        self.assertEqual(summary["additional_b"]["additional_count"], "1")
        self.assertNotIn("ghost", summary)

    def test_windows_subdirectory_key_matches_report_diagnostics(self) -> None:
        photo_dir = PureWindowsPath("C:/Photos")
        image_path = photo_dir / "subdir" / "bird.jpg"
        self.assertEqual(relative_file_key(image_path, photo_dir), "subdir/bird.jpg")
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            species = {
                latin: {"鸟种编号": latin, "中文名": chinese, "拉丁学名": latin, "英文名称": ""}
                for latin, chinese in (("primary", "主鸟"), ("extra", "额外鸟"))
            }
            write_reports(
                output_dir, photo_dir,
                [{"file_name": image_path, "classification": "primary", "score": .81}],
                species, [], 1, .5, 1.0,
                {"species_file": 0.0, "model_load": 0.0, "candidate_text": 0.0,
                 "image_inference": 0.0, "report_writing": 0.0},
                {"subdir/bird.jpg": {
                    "final_source": "crop", "crop_used": "true",
                    "selected_crop_file": "diagnostics/crop_runtime/bird.jpg",
                    "detection_confidence": ".800000", "bbox_area_ratio": ".04000000",
                    "crop_top1_species": "primary", "crop_top1_score": ".810000",
                    "primary_species": "primary", "primary_score": ".810000",
                    "additional_species": "extra", "additional_scores": ".930000", "additional_count": 1,
                }},
            )
            with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                row = next(csv.DictReader(handle))
            with (output_dir / "species_summary.csv").open(encoding="utf-8-sig", newline="") as handle:
                summary = {item["拉丁学名"]: item for item in csv.DictReader(handle)}

        self.assertEqual(row["file_name"], "subdir/bird.jpg")
        self.assertEqual(row["final_source"], "crop")
        self.assertEqual(row["crop_used"], "true")
        self.assertEqual(row["selected_crop_file"], "diagnostics/crop_runtime/bird.jpg")
        self.assertEqual(row["detection_confidence"], ".800000")
        self.assertEqual(row["bbox_area_ratio"], ".04000000")
        self.assertEqual(row["crop_top1_species"], "主鸟")
        self.assertEqual(row["crop_top1_score"], ".810000")
        self.assertEqual(row["primary_species"], "主鸟")
        self.assertEqual(row["additional_species"], "额外鸟")
        self.assertEqual(row["additional_scores"], ".930000")
        self.assertEqual(row["additional_count"], "1")
        self.assertEqual(summary["extra"]["additional_count"], "1")
        self.assertEqual(summary["extra"]["best_image"], "subdir/bird.jpg")

    def parse(self, extra: list[str] | None = None):
        old_argv = sys.argv
        fake_bioclip = ModuleType("bioclip")
        fake_predict = ModuleType("bioclip.predict")
        fake_predict.OPENA_AI_IMAGENET_TEMPLATE = ["template"] * 80
        fake_bioclip.predict = fake_predict
        try:
            sys.argv = ["scan_birds.py", "photos", "--species-file", "species.csv", *(extra or [])]
            with patch.dict(sys.modules, {"bioclip": fake_bioclip, "bioclip.predict": fake_predict}):
                return parse_args()
        finally:
            sys.argv = old_argv

    def test_default_crop_and_model(self) -> None:
        args = self.parse()
        self.assertTrue(args.crop)
        self.assertEqual(args.model, "bioclip25")
        self.assertEqual(args.top_k, 1)
        self.assertEqual(args.min_bbox_area_ratio, DEFAULT_MIN_BBOX_AREA_RATIO)
        self.assertIsNone(args.max_additional_det_index)

    def test_additional_index_limit_validation(self) -> None:
        self.assertEqual(self.parse(["--max-additional-det-index", "30"]).max_additional_det_index, 30)
        self.assertEqual(self.parse(["--max-additional-det-index", "1"]).max_additional_det_index, 1)
        for value in ("0", "-1", "1.5"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.parse(["--max-additional-det-index", value])

    def test_min_bbox_area_ratio_can_be_overridden(self) -> None:
        self.assertEqual(self.parse(["--min-bbox-area-ratio", "0.001"]).min_bbox_area_ratio, .001)

    def test_top_k_can_be_overridden(self) -> None:
        self.assertEqual(self.parse(["--top-k", "7"]).top_k, 7)

    def test_no_crop_flag(self) -> None:
        self.assertFalse(self.parse(["--no-crop"]).crop)

    def test_min_bbox_area_ratio_does_not_enable_crop_in_no_crop_mode(self) -> None:
        args = self.parse(["--no-crop", "--min-bbox-area-ratio", "0.01"])
        self.assertFalse(args.crop)
        self.assertEqual(args.min_bbox_area_ratio, .01)

    def test_both_models_accept_crop_and_no_crop_modes(self) -> None:
        for model in ("bioclip2", "bioclip25"):
            self.assertTrue(self.parse(["--model", model, "--crop"]).crop)
            self.assertFalse(self.parse(["--model", model, "--no-crop"]).crop)


class MainRecoveryTests(unittest.TestCase):
    def run_primary_case(
        self, detections: list[tuple[float, tuple[int, int, int, int]]],
        crop_results: dict[int, tuple[str, float]], baseline_score: float = .8,
        max_index: int | None = None,
    ) -> tuple[list[dict[str, str]], list[str], list[list[str]]]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo_dir = root / "photos"
            photo_dir.mkdir()
            source = photo_dir / "bird.png"
            output_dir = root / "report"
            args = SimpleNamespace(
                species_file=root / "species.csv", photo_dir=photo_dir, output_dir=output_dir,
                model="bioclip25", device="cpu", prompt_count=80, top_k=1,
                batch_size=4, threshold=.5, crop=True,
                min_bbox_area_ratio=DEFAULT_MIN_BBOX_AREA_RATIO,
                max_additional_det_index=max_index,
            )
            species = {
                name: {"鸟种编号": str(index), "中文名": name, "拉丁学名": name, "英文名称": name}
                for index, name in enumerate(("baseline", "crop1", "crop2"), start=1)
            }

            class FakeImage:
                size = (100, 100)

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def convert(self, _mode):
                    return self

                def crop(self, _bounds):
                    return self

                def save(self, path):
                    Path(path).write_bytes(b"crop")

            fake_pil = ModuleType("PIL")
            fake_pil.Image = SimpleNamespace(open=lambda _path: FakeImage())
            prediction_calls: list[list[str]] = []

            def fake_predict(_classifier, paths, _top_k, _batch_size):
                path_strings = [str(path) for path in paths]
                prediction_calls.append(path_strings)
                if len(prediction_calls) == 1:
                    return [{"file_name": str(source), "classification": "baseline", "score": baseline_score}], []
                return [
                    {"file_name": path, "classification": crop_results[index][0], "score": crop_results[index][1]}
                    for path in path_strings
                    if (index := int(Path(path).stem.rsplit("__det", 1)[1])) in crop_results
                ], []

            with (
                patch("scan_birds.parse_args", return_value=args),
                patch("scan_birds.load_species", return_value=species),
                patch("scan_birds.find_images", return_value=[source]),
                patch("scan_birds.validate_images", return_value=([source], [])),
                patch("scan_birds.build_bioclip25_classifier", return_value=(object(), 0.0, False, root / "cache.pt")),
                patch("scan_birds.predict_resiliently", side_effect=fake_predict),
                patch("megadetector_utils.load_detector", return_value=Mock()),
                patch("megadetector_utils.extract_animals", return_value=detections),
                patch.dict(sys.modules, {"PIL": fake_pil}),
            ):
                self.assertEqual(main(), 0)

            with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(list(rows[0])[-1], "additional_crop_files")
            for row in rows:
                names = row["additional_species"].split("|") if row["additional_species"] else []
                scores = row["additional_scores"].split("|") if names else []
                paths = row["additional_crop_files"].split("|") if names else []
                self.assertEqual(len(names), len(scores))
                self.assertEqual(len(names), len(paths))
                if not names:
                    self.assertEqual(row["additional_crop_files"], "")
                for name, score, crop_file in zip(names, scores, paths):
                    self.assertTrue((output_dir / crop_file).is_file())
                    index = int(Path(crop_file).stem.rsplit("__det", 1)[1])
                    self.assertEqual((name, score), (crop_results[index][0], f"{crop_results[index][1]:.6f}"))
            crop_files = sorted(p.name for p in (output_dir / "diagnostics" / "crop_runtime").glob("*"))
            self.last_summary = (output_dir / "run_summary.txt").read_text(encoding="utf-8")
            return rows, crop_files, prediction_calls

    def test_additional_index_limit_and_default_preserve_primary_and_provenance(self) -> None:
        detections = [(.9, (0, 0, 10, 10))] * 33
        detections[1] = (.9, (0, 0, 1, 1))  # det02 is too small; later indices stay unchanged.
        detections[32] = (.9, (0, 0, 1, 1))  # Area filtering precedes the index-limit count.
        results = {1: ("crop1", .8), 3: ("baseline", .89), 30: ("crop2", .91),
                   31: ("crop2", .99), 32: ("baseline", .95)}
        default, default_files, _ = self.run_primary_case(detections, results)
        self.assertEqual(default[0]["additional_species"], "crop2|baseline")
        self.assertIn("__det31.png", default[0]["additional_crop_files"])
        self.assertEqual(len(default_files), 31)
        self.assertIn("Detections skipped by additional index limit: 0", self.last_summary)
        limited, limited_files, calls = self.run_primary_case(detections, results, max_index=30)
        self.assertEqual(limited[0]["拉丁学名"], default[0]["拉丁学名"])
        self.assertEqual(limited[0]["final_source"], default[0]["final_source"])
        self.assertTrue(limited[0]["selected_crop_file"].endswith("__det01.png"))
        self.assertEqual(limited[0]["additional_species"], "crop2")
        self.assertEqual(limited[0]["additional_scores"], "0.910000")
        self.assertTrue(limited[0]["additional_crop_files"].endswith("__det30.png"))
        self.assertEqual(len(limited_files), 29)
        self.assertFalse(any("__det31" in p or "__det32" in p for p in calls[1]))
        self.assertIn("Small bbox detections skipped: 2", self.last_summary)
        self.assertIn("Detections skipped by additional index limit: 2", self.last_summary)
        self.assertIn("Classified additional detections below 0.90: 1", self.last_summary)

    def test_limit_one_preserves_baseline_fallback(self) -> None:
        rows, files, _ = self.run_primary_case(
            [(.9, (0, 0, 40, 25)), (.9, (0, 0, 10, 10))],
            {1: ("crop1", .99), 2: ("crop2", .99)}, max_index=1,
        )
        self.assertEqual(rows[0]["拉丁学名"], "baseline")
        self.assertEqual(rows[0]["crop_top1_species"], "crop1")
        self.assertEqual(rows[0]["additional_species"], "")
        self.assertEqual(len(files), 1)

    def test_additional_crop_sources_survive_deduplication_and_filters(self) -> None:
        rows, _, _ = self.run_primary_case(
            [(.9, (0, 0, 10, 10))] * 8,
            {1: ("crop1", .4), 2: ("crop2", .91), 3: ("baseline", .92),
             4: ("crop2", .97), 5: ("crop1", .99), 6: ("baseline", .89),
             7: ("crop2", .97)},
        )
        row = rows[0]
        self.assertEqual(row["additional_species"], "crop2|baseline")
        self.assertEqual(row["additional_scores"], "0.970000|0.920000")
        paths = row["additional_crop_files"].split("|")
        self.assertTrue(paths[0].endswith("__det04.png"))
        self.assertTrue(paths[1].endswith("__det03.png"))

    def test_det01_crop_replaces_higher_scoring_baseline(self) -> None:
        rows, crop_files, calls = self.run_primary_case(
            [(.9, (0, 0, 10, 10))], {1: ("crop1", .2)}, baseline_score=.99,
        )
        self.assertEqual(len(crop_files), 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(rows[0]["拉丁学名"], "crop1")
        self.assertEqual(rows[0]["final_source"], "crop")
        self.assertEqual(rows[0]["primary_score"], "0.200000")
        self.assertTrue(rows[0]["selected_crop_file"].endswith("det01.png"))

    def test_det01_above_size_gate_keeps_baseline_and_is_not_additional(self) -> None:
        rows, crop_files, calls = self.run_primary_case(
            [(.9, (0, 0, 40, 25))], {1: ("crop1", .99)},
        )
        self.assertEqual(len(crop_files), 1)
        self.assertEqual(len(calls[1]), 1)
        self.assertEqual(rows[0]["拉丁学名"], "baseline")
        self.assertEqual(rows[0]["final_source"], "baseline")
        self.assertEqual(rows[0]["crop_top1_species"], "crop1")
        self.assertEqual(rows[0]["additional_species"], "")

    def test_det01_without_classification_keeps_baseline_and_det02_additional(self) -> None:
        rows, crop_files, calls = self.run_primary_case(
            [(.9, (0, 0, 10, 10)), (.9, (10, 10, 20, 20))],
            {2: ("crop2", .95)},
        )
        self.assertEqual(len(crop_files), 2)
        self.assertEqual(len(calls[1]), 2)
        self.assertEqual(rows[0]["拉丁学名"], "baseline")
        self.assertEqual(rows[0]["final_source"], "baseline")
        self.assertEqual(rows[0]["crop_top1_species"], "")
        self.assertEqual(rows[0]["additional_species"], "crop2")
        self.assertEqual(rows[0]["additional_scores"], "0.950000")

    def test_det02_above_size_gate_can_still_be_additional(self) -> None:
        rows, crop_files, calls = self.run_primary_case(
            [(.9, (0, 0, 10, 10)), (.9, (10, 10, 50, 35))],
            {1: ("crop1", .2), 2: ("crop2", .95)},
        )
        self.assertEqual(len(crop_files), 2)
        self.assertEqual(len(calls[1]), 2)
        self.assertEqual(rows[0]["拉丁学名"], "crop1")
        self.assertEqual(rows[0]["additional_species"], "crop2")
        self.assertEqual(rows[0]["additional_scores"], "0.950000")

    def test_small_bbox_is_skipped_and_boundary_bbox_is_cropped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo_dir = root / "photos"
            photo_dir.mkdir()
            source = photo_dir / "bird.png"
            output_dir = root / "report"
            args = SimpleNamespace(
                species_file=root / "species.csv", photo_dir=photo_dir, output_dir=output_dir,
                model="bioclip25", device="cpu", prompt_count=80, top_k=1,
                batch_size=4, threshold=.5, crop=True,
                min_bbox_area_ratio=DEFAULT_MIN_BBOX_AREA_RATIO, max_additional_det_index=None,
            )
            species = {
                name: {"鸟种编号": str(index), "中文名": name, "拉丁学名": name, "英文名称": name}
                for index, name in enumerate(("baseline", "crop"), start=1)
            }

            class FakeImage:
                size = (100, 100)

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def convert(self, _mode):
                    return self

                def crop(self, _bounds):
                    return self

                def save(self, path):
                    Path(path).write_bytes(b"crop")

            fake_pil = ModuleType("PIL")
            fake_pil.Image = SimpleNamespace(open=lambda _path: FakeImage())
            detections = [
                (.9, (0, 0, 2, 1)),   # 0.0002: skipped
                (.9, (0, 0, 3, 1)),   # 0.0003: retained
                (.9, (0, 0, 4, 1)),   # 0.0004: retained
            ]
            prediction_calls: list[list[str]] = []

            def fake_predict(_classifier, paths, _top_k, _batch_size):
                path_strings = [str(path) for path in paths]
                prediction_calls.append(path_strings)
                if len(prediction_calls) == 1:
                    return [{"file_name": str(source), "classification": "baseline", "score": .8}], []
                return [
                    {"file_name": path, "classification": "crop", "score": .95}
                    for path in path_strings
                ], []

            with (
                patch("scan_birds.parse_args", return_value=args),
                patch("scan_birds.load_species", return_value=species),
                patch("scan_birds.find_images", return_value=[source]),
                patch("scan_birds.validate_images", return_value=([source], [])),
                patch("scan_birds.build_bioclip25_classifier", return_value=(object(), 0.0, False, root / "cache.pt")),
                patch("scan_birds.predict_resiliently", side_effect=fake_predict),
                patch("megadetector_utils.load_detector", return_value=Mock()),
                patch("megadetector_utils.extract_animals", return_value=detections),
                patch.dict(sys.modules, {"PIL": fake_pil}),
            ):
                self.assertEqual(main(), 0)

            crop_files = list((output_dir / "diagnostics" / "crop_runtime").glob("*"))
            self.assertEqual(len(crop_files), 2)
            self.assertEqual(len(prediction_calls[1]), 2)
            with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["拉丁学名"], "baseline")
            self.assertEqual(rows[0]["final_source"], "baseline")
            self.assertEqual(rows[0]["additional_species"], "crop")
            self.assertEqual(rows[0]["selected_crop_file"], "")
            summary = (output_dir / "run_summary.txt").read_text(encoding="utf-8")
            self.assertIn("Small bbox detections skipped: 1", summary)
            self.assertIn("Min bbox area ratio: 0.0003", summary)

    def test_no_crop_mode_ignores_min_bbox_area_ratio(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo_dir = root / "photos"
            photo_dir.mkdir()
            source = photo_dir / "bird.png"
            output_dir = root / "report"
            args = SimpleNamespace(
                species_file=root / "species.csv", photo_dir=photo_dir, output_dir=output_dir,
                model="bioclip25", device="cpu", prompt_count=80, top_k=1,
                batch_size=1, threshold=.5, crop=False, min_bbox_area_ratio=.9, max_additional_det_index=None,
            )
            species = {
                "bird": {"鸟种编号": "1", "中文名": "鸟", "拉丁学名": "bird", "英文名称": "Bird"}
            }
            with (
                patch("scan_birds.parse_args", return_value=args),
                patch("scan_birds.load_species", return_value=species),
                patch("scan_birds.find_images", return_value=[source]),
                patch("scan_birds.validate_images", return_value=([source], [])),
                patch("scan_birds.build_bioclip25_classifier", return_value=(object(), 0.0, False, root / "cache.pt")),
                patch("scan_birds.predict_resiliently", return_value=([{"file_name": str(source), "classification": "bird", "score": .8}], [])),
                patch("megadetector_utils.load_detector") as load_detector,
            ):
                self.assertEqual(main(), 0)
            load_detector.assert_not_called()
            self.assertFalse((output_dir / "diagnostics" / "crop_runtime").exists())
            with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["拉丁学名"], "bird")

    def test_all_small_detections_fall_back_to_baseline_without_crop_inference(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo_dir = root / "photos"
            photo_dir.mkdir()
            source = photo_dir / "bird.png"
            output_dir = root / "report"
            args = SimpleNamespace(
                species_file=root / "species.csv", photo_dir=photo_dir, output_dir=output_dir,
                model="bioclip25", device="cpu", prompt_count=80, top_k=1,
                batch_size=4, threshold=.5, crop=True,
                min_bbox_area_ratio=DEFAULT_MIN_BBOX_AREA_RATIO, max_additional_det_index=None,
            )
            species = {
                "bird": {"鸟种编号": "1", "中文名": "鸟", "拉丁学名": "bird", "英文名称": "Bird"}
            }

            class FakeImage:
                size = (100, 100)

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def convert(self, _mode):
                    return self

                def crop(self, _bounds):
                    raise AssertionError("filtered detections must not be cropped")

            fake_pil = ModuleType("PIL")
            fake_pil.Image = SimpleNamespace(open=lambda _path: FakeImage())
            predict = Mock(return_value=([{"file_name": str(source), "classification": "bird", "score": .8}], []))
            detections = [(.9, (0, 0, 2, 1)), (.9, (0, 0, 1, 2))]
            with (
                patch("scan_birds.parse_args", return_value=args),
                patch("scan_birds.load_species", return_value=species),
                patch("scan_birds.find_images", return_value=[source]),
                patch("scan_birds.validate_images", return_value=([source], [])),
                patch("scan_birds.build_bioclip25_classifier", return_value=(object(), 0.0, False, root / "cache.pt")),
                patch("scan_birds.predict_resiliently", predict),
                patch("megadetector_utils.load_detector", return_value=Mock()),
                patch("megadetector_utils.extract_animals", return_value=detections),
                patch.dict(sys.modules, {"PIL": fake_pil}),
            ):
                self.assertEqual(main(), 0)

            predict.assert_called_once()
            self.assertEqual(len(predict.call_args.args[1]), 1)
            self.assertEqual(len(list((output_dir / "diagnostics" / "crop_runtime").glob("*"))), 0)
            with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["拉丁学名"], "bird")
            self.assertEqual(rows[0]["final_source"], "baseline")
            self.assertEqual(rows[0]["crop_used"], "false")
            summary = (output_dir / "run_summary.txt").read_text(encoding="utf-8")
            self.assertIn("Small bbox detections skipped: 2", summary)

    def run_baseline_failure_case(self, crop_succeeds: bool) -> tuple[int, list[dict[str, str]], str]:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photo_dir = root / "photos"
            photo_dir.mkdir()
            source = photo_dir / "bird.png"
            output_dir = root / "report"
            args = SimpleNamespace(
                species_file=root / "species.csv", photo_dir=photo_dir, output_dir=output_dir,
                model="bioclip25", device="cpu", prompt_count=80, top_k=1,
                batch_size=1, threshold=.5, crop=True,
                min_bbox_area_ratio=DEFAULT_MIN_BBOX_AREA_RATIO, max_additional_det_index=None,
            )
            species = {
                "bird": {"鸟种编号": "1", "中文名": "鸟", "拉丁学名": "bird", "英文名称": "Bird"}
            }
            calls = 0

            def fake_predict(_classifier, paths, _top_k, _batch_size):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return [], [(source, "BioCLIP prediction failed: baseline")]
                if crop_succeeds:
                    return [{"file_name": str(paths[0]), "classification": "bird", "score": .95}], []
                return [], [(paths[0], "BioCLIP prediction failed: crop")]

            class FakeImage:
                size = (10, 10)

                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return None

                def convert(self, _mode):
                    return self

                def crop(self, _bounds):
                    return self

                def save(self, _path):
                    return None

            fake_pil = ModuleType("PIL")
            fake_pil.Image = SimpleNamespace(open=lambda _path: FakeImage())
            with (
                patch("scan_birds.parse_args", return_value=args),
                patch("scan_birds.load_species", return_value=species),
                patch("scan_birds.find_images", return_value=[source]),
                patch("scan_birds.validate_images", return_value=([source], [])),
                patch("scan_birds.build_bioclip25_classifier", return_value=(object(), 0.0, False, root / "cache.pt")),
                patch("scan_birds.predict_resiliently", side_effect=fake_predict),
                patch("megadetector_utils.load_detector", return_value=Mock()),
                patch("megadetector_utils.extract_animals", return_value=[(.8, (0, 0, 2, 2))]),
                patch.dict(sys.modules, {"PIL": fake_pil}),
            ):
                exit_code = main()

            with (output_dir / "predictions.csv").open(encoding="utf-8-sig", newline="") as handle:
                predictions = list(csv.DictReader(handle))
            summary = (output_dir / "run_summary.txt").read_text(encoding="utf-8")
        self.assertEqual(calls, 2)
        return exit_code, predictions, summary

    def test_baseline_failure_recovered_by_crop_is_final_success(self) -> None:
        exit_code, predictions, summary = self.run_baseline_failure_case(True)
        self.assertEqual(exit_code, 0)
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["final_source"], "crop")
        self.assertIn("Successful: 1", summary)
        self.assertIn("Failed: 0", summary)

    def test_baseline_and_crop_failure_is_final_failure(self) -> None:
        exit_code, predictions, summary = self.run_baseline_failure_case(False)
        self.assertEqual(exit_code, 2)
        self.assertEqual(predictions, [])
        self.assertIn("Successful: 0", summary)
        self.assertIn("Failed: 1", summary)


class MegaDetectorCheckpointTests(unittest.TestCase):
    def test_existing_official_checkpoint_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoints" / MODEL_FILENAME
            checkpoint.parent.mkdir()
            checkpoint.write_bytes(b"cached")
            download = Mock()
            torch = SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: directory,
                                                        download_url_to_file=download))
            self.assertEqual(official_checkpoint(torch), checkpoint.resolve())
            download.assert_not_called()

    def test_missing_official_checkpoint_is_downloaded_to_torch_hub_cache(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            def download(url: str, destination: str, progress: bool) -> None:
                self.assertEqual(url, MODEL_URL)
                self.assertTrue(progress)
                Path(destination).write_bytes(b"official weights")

            torch = SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: directory,
                                                        download_url_to_file=Mock(side_effect=download)))
            checkpoint = official_checkpoint(torch)
            self.assertEqual(checkpoint, (Path(directory) / "checkpoints" / MODEL_FILENAME).resolve())
            self.assertEqual(checkpoint.read_bytes(), b"official weights")
            self.assertEqual(list(checkpoint.parent.iterdir()), [checkpoint])

    def test_failed_download_does_not_leave_a_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            def download(url: str, destination: str, progress: bool) -> None:
                Path(destination).write_bytes(b"partial")
                raise OSError("download interrupted")

            torch = SimpleNamespace(hub=SimpleNamespace(get_dir=lambda: directory,
                                                        download_url_to_file=download))
            with self.assertRaisesRegex(OSError, "download interrupted"):
                official_checkpoint(torch)
            self.assertEqual(list((Path(directory) / "checkpoints").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
