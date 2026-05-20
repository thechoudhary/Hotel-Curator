from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hotel_quality.config import OutputConfig, PipelineConfig
from hotel_quality.logging_utils import configure_logging
from hotel_quality.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hotel review quality attribute pipeline.")
    parser.add_argument("--input", required=True, help="CSV/XLSX file with review text and rating columns.")
    parser.add_argument("--output-dir", default=None, help="Directory for pipeline outputs.")
    parser.add_argument("--review-col", default=None, help="Review text column name.")
    parser.add_argument("--rating-col", default=None, help="Overall rating column name.")
    parser.add_argument("--hotel-id-col", default=None, help="Optional real hotel ID column name.")
    parser.add_argument("--category-col", default=None, help="Optional hotel category/type column name.")
    parser.add_argument("--geography-col", default=None, help="Optional hotel geography/location column name.")
    parser.add_argument("--synthetic-group-size", type=int, default=None, help="Rows per synthetic hotel.")
    parser.add_argument("--min-attribute-evidence", type=int, default=None)
    parser.add_argument("--min-total-evidence", type=int, default=None)
    parser.add_argument("--active-learning-limit", type=int, default=None)
    parser.add_argument("--minilm-model-name", default=None, help="MiniLM sentence-transformers model name.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional log file path. Defaults to <output-dir>/pipeline.log.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    default_config = PipelineConfig()
    output_dir = Path(args.output_dir) if args.output_dir else default_config.output.output_dir
    config = PipelineConfig(
        review_col=args.review_col or default_config.review_col,
        rating_col=args.rating_col or default_config.rating_col,
        hotel_id_col=args.hotel_id_col or default_config.hotel_id_col,
        category_col=args.category_col or default_config.category_col,
        geography_col=args.geography_col or default_config.geography_col,
        synthetic_group_size=args.synthetic_group_size or default_config.synthetic_group_size,
        min_attribute_evidence=args.min_attribute_evidence or default_config.min_attribute_evidence,
        min_total_evidence=args.min_total_evidence or default_config.min_total_evidence,
        active_learning_limit=args.active_learning_limit or default_config.active_learning_limit,
        minilm_model_name=args.minilm_model_name or default_config.minilm_model_name,
        output=OutputConfig(output_dir=output_dir),
    )
    log_file = args.log_file or str(config.output.output_dir / config.output.log_file)
    configure_logging(args.log_level, log_file)
    paths = run_pipeline(
        input_path=args.input,
        config=config,
    )

    print("Pipeline complete. Artifacts:")
    for name, path in paths.items():
        print(f"- {name}: {Path(path)}")


if __name__ == "__main__":
    main()
