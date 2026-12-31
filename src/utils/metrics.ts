import type { EvaluationMetric, MetricDirection, MetricUnit, TaskType } from "../api/types";

export const REGRESSION_METRICS: EvaluationMetric[] = [
  "root_mean_squared_error",
  "mean_absolute_error",
  "r2",
];

export const BINARY_CLASSIFICATION_METRICS: EvaluationMetric[] = [
  "accuracy",
  "f1",
  "roc_auc",
  "log_loss",
];

export const MULTICLASS_CLASSIFICATION_METRICS: EvaluationMetric[] = [
  "accuracy",
  "log_loss",
];

export function getSupportedMetrics(taskType: TaskType, classCount: number): EvaluationMetric[] {
  if (taskType === "regression") return REGRESSION_METRICS;
  return classCount > 2 ? MULTICLASS_CLASSIFICATION_METRICS : BINARY_CLASSIFICATION_METRICS;
}

export function formatDirectionArrow(direction?: MetricDirection): string {
  if (direction === "higher") return "↑";
  if (direction === "lower") return "↓";
  return "";
}

export function formatMetricUnit(unit?: MetricUnit): string {
  switch (unit) {
    case "fraction":
      return "fraction";
    case "nats":
      return "nats";
    case "target_units":
      return "target units";
    case "dimensionless":
      return "dimensionless";
    default:
      return "";
  }
}
