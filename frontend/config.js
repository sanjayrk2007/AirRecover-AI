// AirRecover-AI frontend configuration.
// Override by setting window.AIRRECOVER_API_BASE before this script loads,
// or by editing the value below to match your backend deployment.
window.AIRRECOVER_CONFIG = {
  apiBase: window.AIRRECOVER_API_BASE || "http://127.0.0.1:8000",
  // Display-only watch threshold for uncalibrated low-confidence cancellation scores.
  // Never modifies model probabilities or MILP inputs.
  cancelWatchThreshold: 0.03,
  // Number of flights to show in relative top-risk rankings.
  topRiskCount: 5,
};
