export type HealthResponse = {
  status: string;
};

export type DatasetColumnProfile = {
  name: string;
  dtype: string;
  missing_count: number;
  missing_percent: number;
  cardinality: number;
};

export type DatasetProfile = {
  rows: number;
  columns_count: number;
  columns: DatasetColumnProfile[];
  duplicate_rows: number;
  target_column_guess: string;
  target_guess_method: string;
  class_imbalance_ratio: number | null;
  warnings: string[];
};

export type TaskType = "classification" | "regression";
export type SplitMethod = "random" | "stratified";
export type HoldoutRole = "validation" | "final_test";
export type ModelPath = "gbdt" | "tfm";
export type TrainingPriority = "accuracy" | "speed" | "explainability";
export type HardwareConstraint = "auto" | "cpu_only";
export type DeviceType = "cpu" | "cuda";

export type ClassificationMetric = "accuracy" | "f1" | "roc_auc" | "log_loss";
export type RegressionMetric =
  | "root_mean_squared_error"
  | "mean_absolute_error"
  | "r2";
export type EvaluationMetric = ClassificationMetric | RegressionMetric;
export type MetricName = EvaluationMetric | "precision" | "recall";

export type PreprocessingSummary = {
  target_column: string;
  task_type: TaskType;
  split_method: SplitMethod;
  test_size: number;
  random_state: number;
  original_rows: number;
  rows_without_target: number;
  training_rows: number;
  validation_rows: number;
  holdout_role: HoldoutRole;
  input_feature_count: number;
  output_feature_count: number;
  numeric_columns: string[];
  categorical_columns: string[];
  dropped_constant_columns: string[];
  missing_feature_values_before_imputation: number;
  warnings: string[];
};

export type RouteDecision = {
  path: ModelPath;
  engine: string;
  priority?: TrainingPriority;
  hardware_constraint?: HardwareConstraint;
  device?: DeviceType;
  training_rows?: number;
  feature_count?: number;
  target_class_count?: number | null;
  rationale: string;
  exclusions: string[];
  override?: ModelPath | null;
  selection_basis?: string;
  performance_evidence_used?: boolean;
  best_model?: string;
  evaluation_metric?: EvaluationMetric;
  [key: string]: unknown;
};

export type TrainingRequest = {
  target_column: string;
  task_type: TaskType;
  time_limit_seconds: number;
  test_size: number;
  random_state: number;
  evaluation_metric?: EvaluationMetric | null;
  priority: TrainingPriority;
  hardware_constraint: HardwareConstraint;
  path_override: ModelPath | null;
};

export type StoredTrainingConfig = Partial<TrainingRequest> & {
  attempt_id?: string;
  path?: ModelPath;
  engine?: string;
  device?: DeviceType;
  presets?: string;
  [key: string]: unknown;
};

export type RunStatus = "queued" | "running" | "succeeded" | "failed";

export type RunRead = {
  id: string;
  dataset_pointer?: string | null;
  raw_requirements_text?: string | null;
  parsed_requirements?: Record<string, unknown> | null;
  profile: DatasetProfile | null;
  preprocessing?: PreprocessingSummary | null;
  training_config: StoredTrainingConfig | null;
  leaderboard?: Record<string, unknown>[] | null;
  error_stage: string | null;
  error_message: string | null;
  route: RouteDecision | null;
  status: RunStatus;
  created_at?: string;
};

export type MetricDirection = "higher" | "lower";
export type MetricUnit = "fraction" | "target_units" | "nats" | "dimensionless";
export type ClassLabel = string | boolean | intOrFloat;
type intOrFloat = number;

export type Metric = {
  value: number | null;
  direction: MetricDirection;
  unit?: MetricUnit;
};

export type ModelScores = {
  model: string;
  metrics: Partial<Record<MetricName, Metric>> & Record<string, Metric | undefined>;
  warnings: string[];
};

export type LeaderboardEntry = ModelScores & {
  rank: number | null;
  selected: boolean;
};

export type EvaluationSplit = {
  partition?: "final_test";
  method: SplitMethod;
  random_state?: number;
  test_size?: number;
  training_rows: number;
  test_rows: number;
  row_indices_sha256?: string;
};

export type EvaluationResult = {
  task_type: TaskType;
  target_column: string;
  split: EvaluationSplit;
  primary_metric: EvaluationMetric;
  selected_model: string;
  class_labels?: ClassLabel[] | null;
  positive_class?: ClassLabel | null;
  averaging?: "binary" | "macro" | null;
  leaderboard: LeaderboardEntry[];
  baseline: ModelScores;
};

export type EvaluationArtifact = {
  schema_version: 1;
  run_id: string;
  attempt_id: string;
  engine: string;
  result: EvaluationResult;
};

export type EvaluationStatus = "pending" | "completed" | "failed" | "unavailable";

export type EvaluationRead = {
  run_id: string;
  attempt_id?: string | null;
  status: EvaluationStatus;
  detail: string | null;
  evaluation: EvaluationArtifact | null;
};

export type RunArtifactRead = {
  id: string;
  run_id: string;
  type: string;
  storage_path: string;
  created_at: string;
};

/** Backwards-compatible aliases matching the original src/api.ts exports */
export type Column = DatasetColumnProfile;
export type Run = RunRead;
export type Evaluation = EvaluationRead;
export type Artifact = RunArtifactRead;
