from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class OutputConfig:
    output_dir: Path = Path("artifacts")
    model_dir_name: str = "models"
    sentence_signals_file: str = "sentence_signals.csv"
    hotel_attribute_scores_file: str = "hotel_attribute_scores.csv"
    hotel_tiers_file: str = "hotel_tiers.csv"
    review_predictions_file: str = "review_predictions.csv"
    labeled_sentence_sample_file: str = "labeled_sentence_sample.csv"
    active_learning_file: str = "active_learning_queue.csv"
    fairness_report_file: str = "fairness_report.csv"
    ui_report_file: str = "hotel_quality_report.html"
    sentiment_model_file: str = "sentiment_model.joblib"
    log_file: str = "pipeline.log"

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_dir", Path(self.output_dir))


@dataclass(frozen=True)
class PipelineConfig:
    review_col: str = "Review"
    rating_col: str = "Rating"
    hotel_id_col: str | None = None
    category_col: str | None = None
    geography_col: str | None = None
    synthetic_group_size: int = 25
    min_attribute_evidence: int = 2
    min_total_evidence: int = 5
    active_learning_limit: int = 50
    minilm_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    output: OutputConfig = field(default_factory=OutputConfig)

    def with_output_dir(self, output_dir: str | Path | None) -> "PipelineConfig":
        if output_dir is None:
            return self
        return PipelineConfig(
            review_col=self.review_col,
            rating_col=self.rating_col,
            hotel_id_col=self.hotel_id_col,
            category_col=self.category_col,
            geography_col=self.geography_col,
            synthetic_group_size=self.synthetic_group_size,
            min_attribute_evidence=self.min_attribute_evidence,
            min_total_evidence=self.min_total_evidence,
            active_learning_limit=self.active_learning_limit,
            minilm_model_name=self.minilm_model_name,
            output=OutputConfig(
                output_dir=Path(output_dir),
                model_dir_name=self.output.model_dir_name,
                sentence_signals_file=self.output.sentence_signals_file,
                hotel_attribute_scores_file=self.output.hotel_attribute_scores_file,
                hotel_tiers_file=self.output.hotel_tiers_file,
                review_predictions_file=self.output.review_predictions_file,
                labeled_sentence_sample_file=self.output.labeled_sentence_sample_file,
                active_learning_file=self.output.active_learning_file,
                fairness_report_file=self.output.fairness_report_file,
                ui_report_file=self.output.ui_report_file,
                sentiment_model_file=self.output.sentiment_model_file,
                log_file=self.output.log_file,
            ),
        )
