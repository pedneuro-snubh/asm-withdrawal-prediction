"""Every output location, in one place. All outputs live under one results directory."""
import os


class Paths:
    def __init__(self, root):
        self.root = root
        self.models = os.path.join(root, "models")
        self.development = os.path.join(root, "development")
        self.temporal = os.path.join(root, "temporal")
        self.tables = os.path.join(root, "tables")
        self.figures = os.path.join(root, "figures")
        for d in (self.models, self.development, self.temporal, self.tables, self.figures):
            os.makedirs(d, exist_ok=True)
        self.model_summary = os.path.join(self.development, "model_summary.csv")
        self.report = os.path.join(root, "results.md")

    def model(self, family, cohort):
        return os.path.join(self.models, f"{family}_{cohort}.joblib")

    def selected_model(self, cohort):
        return os.path.join(self.models, f"selected_{cohort}.joblib")

    def platt_model(self, cohort):
        return os.path.join(self.models, f"selected_platt_{cohort}.joblib")

    def oof(self, cohort):
        return os.path.join(self.development, f"oof_predictions_{cohort}.csv")

    def shap_importance(self, cohort):
        return os.path.join(self.development, f"shap_importance_{cohort}.csv")

    def predictions(self, cohort):
        return os.path.join(self.temporal, f"predictions_{cohort}.csv")

    def table(self, name):
        return os.path.join(self.tables, f"{name}.csv")
