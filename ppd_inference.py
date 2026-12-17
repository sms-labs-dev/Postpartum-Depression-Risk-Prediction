"""Standalone inference engine for the PPD V2 stacking model."""

import json
import hashlib
import platform
import importlib.metadata as package_metadata

from pathlib import Path
from collections.abc import Mapping

import joblib
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def require(condition, message):

    if not condition:

        raise RuntimeError(message)


class PPDModel:

    def __init__(self):

        metadata_path = MODEL_DIR / "model_metadata.json"

        schema_path = MODEL_DIR / "input_schema.json"

        model_path = MODEL_DIR / "ppd_model.joblib"

        self.metadata = json.loads(

            metadata_path.read_text(encoding="utf-8")

        )

        self.schema = json.loads(

            schema_path.read_text(encoding="utf-8")

        )

        # Verify local artifact consistency

        require(

            sha256_file(model_path)
            == self.metadata["model_sha256"]
            == self.schema["model_sha256"],

            "Model checksum mismatch."

        )

        require(

            sha256_file(schema_path)
            == self.metadata["schema_sha256"],

            "Schema checksum mismatch."

        )

        require(

            self.metadata["candidate_id"]
            == self.schema["candidate_id"]
            == "ENS|Stacking|F15-C01",

            "Unexpected model candidate."

        )

        # Verify runtime compatibility

        environment = self.metadata["environment"]

        require(

            platform.python_version()
            == environment["python"],

            "Python version mismatch."

        )

        for name, expected in environment["packages"].items():

            require(

                package_metadata.version(name) == expected,

                f"Package version mismatch: {name}"

            )

        # Load only the trusted, locally generated model bundle

        self.model = joblib.load(model_path)

        self.features = list(self.schema["feature_order"])

        self.class_order = list(self.model["class_order"])

        self.risk_mapping = {

            str(key): str(value)

            for key, value in self.model["risk_mapping"].items()

        }

        self.base_order = list(self.model["base_model_order"])

        self.meta_feature_order = list(

            self.model["meta_feature_order"]

        )

        self.allowed_categories = {

            item["name"]: set(item["allowed_categories"])

            for item in self.schema["features"]

        }

        # Verify model and schema alignment

        require(

            self.model["candidate_id"]
            == self.metadata["candidate_id"],

            "Loaded candidate mismatch."

        )

        require(

            self.model["configuration_sha256"]
            == self.metadata["configuration_sha256"]
            == self.schema["configuration_sha256"],

            "Configuration mismatch."

        )

        require(

            self.features
            == list(self.model["selected_features"])
            == self.metadata["feature_order"],

            "Feature order mismatch."

        )

        require(

            len(self.features) == 15
            and len(set(self.features)) == 15,

            "Unexpected input feature count."

        )

        require(

            list(self.allowed_categories) == self.features,

            "Schema feature definitions mismatch."

        )

        require(

            self.class_order
            == self.metadata["class_order"]
            == [0, 1, 2],

            "Class order mismatch."

        )

        require(

            self.risk_mapping == self.metadata["risk_mapping"],

            "Risk mapping mismatch."

        )

        require(

            self.base_order
            == self.metadata["base_model_order"]
            == list(self.model["base_pipelines"]),

            "Base model order mismatch."

        )

        expected_meta_order = [

            f"{name}__class_{label}"

            for name in self.base_order

            for label in self.class_order

        ]

        require(

            self.meta_feature_order
            == self.metadata["meta_feature_order"]
            == expected_meta_order,

            "Meta-feature order mismatch."

        )

        # Verify learned encoder categories

        for name in self.base_order:

            pipeline = self.model["base_pipelines"][name]

            encoder = (

                pipeline.named_steps["preprocessor"]

                .named_transformers_["categorical"]

                .named_steps["encoder"]

            )

            require(

                list(encoder.feature_names_in_) == self.features,

                f"{name}: encoder feature order mismatch."

            )

            for item, categories in zip(

                self.schema["features"],

                encoder.categories_

            ):

                require(

                    item["learned_categories"]
                    == [str(value) for value in categories],

                    f"{name}: learned categories mismatch."

                )


    def validate_input(self, record):

        if not isinstance(record, Mapping):

            raise ValueError("Input must be a mapping.")

        missing = set(self.features) - set(record)

        extra = set(record) - set(self.features)

        if missing:

            raise ValueError("Required input fields are missing.")

        if extra:

            raise ValueError("Unexpected input fields.")

        validated = {}

        for feature in self.features:

            value = record[feature]

            if not isinstance(value, str):

                raise ValueError(
                    f"{feature}: a string value is required."
                )

            if not value.strip():

                raise ValueError(
                    f"{feature}: empty input is not allowed."
                )

            if value not in self.allowed_categories[feature]:

                raise ValueError(
                    f"{feature}: invalid category."
                )

            validated[feature] = value

        return validated


    @staticmethod
    def _validate_probabilities(
        probabilities, rows, tolerance
    ):

        probabilities = np.asarray(
            probabilities, dtype=float
        )

        require(

            probabilities.shape == (rows, 3),

            "Unexpected probability shape."

        )

        require(

            np.isfinite(probabilities).all(),

            "Non-finite probability detected."

        )

        require(

            (
                (probabilities >= 0)
                & (probabilities <= 1)
            ).all(),

            "Probability outside valid range."

        )

        require(

            np.allclose(

                probabilities.sum(axis=1),

                1.0,

                atol=tolerance,

                rtol=0

            ),

            "Probability sum verification failed."

        )

        return probabilities


    def _predict_frame(self, X):

        # Internal method for already prepared inputs.
        # Public website inputs must use predict/predict_many.

        require(

            isinstance(X, pd.DataFrame)
            and list(X.columns) == self.features
            and len(X) > 0,

            "Invalid prepared input frame."

        )

        require(

            all(

                isinstance(value, str)

                for value in X.to_numpy().ravel()

            ),

            "Prepared inputs must contain strings."

        )

        meta_parts = []

        for name in self.base_order:

            pipeline = self.model["base_pipelines"][name]

            require(

                list(pipeline.classes_) == self.class_order,

                f"{name}: class order mismatch."

            )

            tolerance = float(

                self.model["probability_sum_atol"][name]

            )

            probabilities = self._validate_probabilities(

                pipeline.predict_proba(X),

                len(X),

                tolerance

            )

            meta_parts.append(probabilities)

        meta_X = pd.DataFrame(

            np.column_stack(meta_parts),

            columns=self.meta_feature_order,

            index=X.index

        )

        meta = self.model["meta_learner"]

        require(

            list(meta.classes_) == self.class_order,

            "Meta-learner class order mismatch."

        )

        return self._validate_probabilities(

            meta.predict_proba(meta_X),

            len(X),

            1e-8

        )


    def predict_many(self, records):

        if not isinstance(records, (list, tuple)) or not records:

            raise ValueError("Provide a non-empty input list.")

        validated = [

            self.validate_input(record)

            for record in records

        ]

        X = pd.DataFrame(

            validated,

            columns=self.features

        ).astype(str)

        probabilities = self._predict_frame(X)

        results = []

        for row in probabilities:

            position = int(np.argmax(row))

            class_id = int(self.class_order[position])

            results.append({

                "class_id": class_id,

                "risk_level": self.risk_mapping[str(class_id)],

                "confidence": float(row[position]),

                "scores": {

                    self.risk_mapping[str(label)]: float(score)

                    for label, score in zip(self.class_order, row)

                }

            })

        return results


    def predict(self, record):

        return self.predict_many([record])[0]
