export type ViewId =
  | "dashboard"
  | "datasets"
  | "experiments"
  | "routing"
  | "results"
  | "explainability"
  | "audit"
  | "predictions"
  | "settings";

export type NavGroupId = "workspace" | "governance" | "system";

export type ViewDefinition = {
  id: ViewId;
  label: string;
  shortTitle: string;
  description: string;
  group: NavGroupId;
  status?: "api_pending" | "planned";
  badgeLabel?: string;
};

export const NAV_GROUPS: { id: NavGroupId; label: string }[] = [
  { id: "workspace", label: "Workspace" },
  { id: "governance", label: "Research & Governance" },
  { id: "system", label: "System" },
];

export const VIEW_DEFINITIONS: ViewDefinition[] = [
  {
    id: "dashboard",
    label: "Dashboard",
    shortTitle: "Overview",
    description: "Platform status, active pipeline, and locally saved run IDs.",
    group: "workspace",
  },
  {
    id: "datasets",
    label: "Datasets",
    shortTitle: "Datasets",
    description: "Upload CSV datasets, describe prediction tasks, and inspect profiles.",
    group: "workspace",
  },
  {
    id: "experiments",
    label: "Experiments",
    shortTitle: "Experiments",
    description: "Configure training parameters, launch runs, and monitor status.",
    group: "workspace",
  },
  {
    id: "routing",
    label: "Intelligent Routing",
    shortTitle: "Routing",
    description: "Inspect TFM vs. GBDT track selection, rationale, and exclusions.",
    group: "workspace",
  },
  {
    id: "results",
    label: "Model Results",
    shortTitle: "Results",
    description: "Review final-test leaderboards, baseline scores, and server artifacts.",
    group: "workspace",
  },
  {
    id: "explainability",
    label: "Explainability",
    shortTitle: "Explainability",
    description: "SHAP, feature importance, and TFM explainability (Module 09).",
    group: "governance",
    status: "api_pending",
    badgeLabel: "API Pending",
  },
  {
    id: "audit",
    label: "Audit Reports",
    shortTitle: "Audit Reports",
    description: "Generated governance and audit report export (Module 09).",
    group: "governance",
    status: "api_pending",
    badgeLabel: "API Pending",
  },
  {
    id: "predictions",
    label: "Predictions",
    shortTitle: "Predictions",
    description: "Interactive inference and prediction inspection workflow.",
    group: "governance",
    status: "planned",
    badgeLabel: "Planned",
  },
  {
    id: "settings",
    label: "Settings",
    shortTitle: "Settings",
    description: "API endpoint readout, backend health checks, and browser storage.",
    group: "system",
  },
];

export function getViewDefinition(id: ViewId): ViewDefinition {
  return VIEW_DEFINITIONS.find((v) => v.id === id) ?? VIEW_DEFINITIONS[0];
}
