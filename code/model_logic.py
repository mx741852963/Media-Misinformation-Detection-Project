import logging
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class MisinformationPipelineSystem:
    def __init__(self, gatekeeper_path=None, stacking_path=None):
        self.THRESHOLDS = {"default": 0.5000, "youden": 0.4159, "f1_max": 0.5366}

        self.gatekeeper_path = gatekeeper_path
        self.stacking_path = stacking_path

        self._gatekeeper = None
        self._stacking_clf = None

    @property
    def gatekeeper(self):
        if self._gatekeeper is None:
            if self.gatekeeper_path is None:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                self.gatekeeper_path = os.path.join(
                    base_dir, "..", "model_pkl", "gatekeeper.pkl"
                )

            if not os.path.exists(self.gatekeeper_path):
                raise FileNotFoundError(
                    f"[ERROR] Gatekeeper pipeline file not found at: {self.gatekeeper_path}"
                )

            logging.info("Loading Gatekeeper Pipeline from disk...")
            self._gatekeeper = joblib.load(self.gatekeeper_path)
        return self._gatekeeper

    @property
    def stacking_clf(self):
        if self._stacking_clf is None:
            if self.stacking_path is None:
                base_dir = os.path.dirname(os.path.abspath(__file__))
                self.stacking_path = os.path.join(
                    base_dir, "..", "model_pkl", "hybrid_stacking_clf_2.pkl"
                )

            if not os.path.exists(self.stacking_path):
                raise FileNotFoundError(
                    f"[ERROR] Stacking Classifier file not found at: {self.stacking_path}"
                )

            logging.info("Loading Stacking Classifier from disk...")
            self._stacking_clf = joblib.load(self.stacking_path)
        return self._stacking_clf

    def _validate_input(self, text):
        """Strict validation to ensure the input is a single valid text string."""
        if text is None:
            raise ValueError("[ERROR] Input text cannot be None.")

        if not isinstance(text, str):
            raise TypeError(f"[ERROR] Input must be a string, got type: {type(text)}")

        if text.strip() == "":
            raise ValueError("[ERROR] Input text is empty or contains only whitespace.")

        return text

    def predict_pipeline(self, text, threshold_mode="default"):
        """
        Full pipeline for a single text input:
        1. Validate that the input is a valid text string.
        2. Pass through the Gatekeeper to check if it is political.
        3. If political, pass through the misinformation model (WELFake); otherwise, skip.
        """
        text = self._validate_input(text)

        if threshold_mode in self.THRESHOLDS:
            threshold = self.THRESHOLDS[threshold_mode]
        else:
            raise ValueError(
                f"[ERROR] Invalid threshold mode '{threshold_mode}'. Choose strictly from: {list(self.THRESHOLDS.keys())}"
            )

        gk_pred = self.gatekeeper.predict([text])[0]

        if gk_pred == 0:
            return {
                "text_snippet": text[:50] + "...",
                "gatekeeper": "unpolitical",
                "prediction": "Not Evaluated (Non-Political)",
                "probability": 0.0,
            }

        proba = self.stacking_clf.predict_proba([text])[0]
        pred = int(proba[1] >= threshold)

        return {
            "text_snippet": text[:50] + "...",
            "gatekeeper": "political",
            "prediction": "Fake" if pred == 1 else "Real",
            "probability": float(proba[pred]),
        }

    def get_clean_word_impact_df(self, text, top_n=5):
        text = self._validate_input(text)

        clf_model = self.stacking_clf
        word_records = []

        for name, pipeline in clf_model.named_estimators_.items():
            tfidf = pipeline.named_steps["tfidf"]
            clf = pipeline.steps[-1][1]

            X_transformed = tfidf.transform([text])
            feature_names = tfidf.get_feature_names_out()
            tfidf_vals = X_transformed.toarray()[0]

            if hasattr(clf, "coef_"):
                coefs = clf.coef_[0]
            elif hasattr(clf, "feature_log_prob_"):
                coefs = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
            else:
                coefs = np.zeros_like(tfidf_vals)

            impacts = tfidf_vals * coefs

            df_words = pd.DataFrame(
                {
                    "Word": feature_names,
                    "Impact": impacts.round(4),
                    "TF-IDF": tfidf_vals.round(4),
                }
            )

            top_words = (
                df_words[df_words["TF-IDF"] > 0]
                .sort_values(by="Impact", ascending=False)
                .head(top_n)
            )

            for _, row in top_words.iterrows():
                word_records.append(
                    {"Word": row["Word"], "Base Model": name, "Impact": row["Impact"]}
                )

        if not word_records:
            return pd.DataFrame()

        df_raw = pd.DataFrame(word_records)
        df_pivot = df_raw.pivot_table(
            index="Word", columns="Base Model", values="Impact"
        ).fillna(0.0)

        df_pivot["Total Impact"] = df_pivot.sum(axis=1)
        df_pivot = df_pivot.sort_values(by="Total Impact", ascending=False)
        df_pivot.index.name = None
        return df_pivot
