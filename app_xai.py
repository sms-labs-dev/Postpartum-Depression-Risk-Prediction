from pathlib import Path

import hashlib
import json
import math

import streamlit as st
import pandas as pd
import altair as alt


ROOT = Path(__file__).resolve().parent

EXPECTED_HASHES = {'models/ppd_model.joblib': 'ec8d7815a9cbe170ac8b56b2dd93f144fef31c8191f665fc4fe17927440e0b58', 'models/input_schema.json': '6bbed4d74a54f3ccb25c3df9685502a6635a2c5975ca8ae24d8f12864732df7d', 'models/model_metadata.json': '73a2db52111f3123d88dd5e76bdb3445eb0eb6e596de4a1a376a91b1889656a1', 'ppd_inference.py': 'bb259d9016d9bb4f4ad153dc9a7458020fdab5865ed6b1c38ded4f9f2fefe64f', 'ppd_explainability_v2.py': '9a2c6b6437427b32a3cb62f75c6f5cd5bc536b472efc097d9be3f2211482c12b'}
METRIC_PATH = ('metrics',)


RISK_NAMES = [
    "Low Risk",
    "Medium Risk",
    "High Risk"
]


st.set_page_config(

    page_title="Postpartum Depression Risk Prediction",

    page_icon="🌿",

    layout="wide",

    initial_sidebar_state="collapsed"

)


def verify_bundle():

    signature = []

    for relative_path, expected_hash in EXPECTED_HASHES.items():

        path = ROOT / relative_path

        if not path.is_file():

            raise RuntimeError(
                "Required inference artifact is missing."
            )

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != expected_hash:

            raise RuntimeError(
                "Inference artifact checksum mismatch."
            )

        signature.append(
            (relative_path, actual_hash)
        )

    return tuple(signature)


@st.cache_resource(show_spinner=False)
def load_engine(bundle_signature):

    import ppd_inference

    if Path(ppd_inference.__file__).resolve() != (
        ROOT / "ppd_inference.py"
    ):

        raise RuntimeError(
            "Unexpected inference module location."
        )

    return ppd_inference.PPDModel()


def load_bundle():

    signature = verify_bundle()

    engine = load_engine(signature)

    schema = json.loads(

        (ROOT / "models" / "input_schema.json")
        .read_text(encoding="utf-8")

    )

    metadata = engine.metadata

    features = schema["feature_order"]

    categories = {

        item["name"]: item["allowed_categories"]

        for item in schema["features"]

    }

    if metadata["candidate_id"] != "ENS|Stacking|F15-C01":

        raise RuntimeError("Unexpected model candidate.")

    if features != metadata["feature_order"]:

        raise RuntimeError("Feature order mismatch.")

    if len(features) != 15:

        raise RuntimeError("Invalid feature count.")

    if list(categories) != features:

        raise RuntimeError("Schema order mismatch.")

    if sum(map(len, categories.values())) != 53:

        raise RuntimeError("Invalid category count.")

    if engine.class_order != [0, 1, 2]:

        raise RuntimeError("Invalid class order.")

    if engine.risk_mapping != {

        "0": "Low Risk",
        "1": "Medium Risk",
        "2": "High Risk"

    }:

        raise RuntimeError("Invalid risk mapping.")

    metrics = metadata["retrospective_holdout"]

    for key in METRIC_PATH:

        metrics = metrics[key]

    return engine, metadata, features, categories, metrics


def render_header():

    st.title("Postpartum Depression Risk Prediction")

    st.caption(
        "EEE 436 | Machine Learning | Academic Research Prototype"
    )

    st.warning(

        "This educational prototype is not a clinical "
        "diagnostic tool. Use synthetic example inputs "
        "for demonstration."

    )

    st.divider()

def render_information_panel(metadata, metrics):

    st.subheader("Project Overview")

    st.write(

        "A machine learning research project exploring "
        "postpartum depression risk classification "
        "among Bangladeshi women."

    )

    st.divider()


    # Dataset information

    st.markdown("#### Dataset")

    development_records = metadata["development_records"]

    holdout_records = metadata["retrospective_holdout"]["records"]

    st.metric(

        "Total Records",

        f"{development_records + holdout_records:,}"

    )

    st.metric(

        "Selected Features",

        metadata["input_feature_count"]

    )

    st.caption(

        f"Development: {development_records:,} records "
        f"({metadata['development_groups']:,} profile groups)"

    )

    st.caption(
        f"Retrospective holdout: {holdout_records} records "
        f"({metadata['retrospective_holdout']['groups']} profile groups)"
    )

    st.divider()


    # Final model

    st.markdown("#### Final Model")

    st.markdown("**Stacking Ensemble**")

    st.caption("Base models")

    for name in metadata["base_model_order"]:

        st.write("• " + name)

    st.caption("Meta-learner")

    st.write("Logistic Regression")

    st.divider()


    # Verified model performance

    st.markdown("#### Model Performance")

    st.caption("Retrospective holdout evaluation")

    for label in [

        "Accuracy",
        "Macro F1-score",
        "High Risk Recall"

    ]:

        value = float(metrics[label])

        st.metric(
            label,
            f"{value * 100:.2f}%"
        )

        st.progress(value)

    st.caption(

        "These results describe the evaluated dataset "
        "and do not establish clinical validity."

    )

    st.divider()


    # Verified explainability finding

    st.markdown("#### Research Finding")

    st.write(

        f"Top permutation feature: {metadata['research_findings']['permutation_top']}. "
        f"Top SHAP feature: {metadata['research_findings']['shap_top']}."

    )

    st.caption(
        "Model importance does not establish causation."
    )

    st.divider()


    # Research team

    st.markdown("#### Research Team")

    st.caption("Group 11 | EEE 436")

    st.write("Maruf Mahmud Khan")
    st.write("Saidul Islam")
    st.write("Saydul Islam Sanjid")

    st.divider()


    # Limitations

    st.markdown("#### Limitations")

    st.write(

        "- Retrospective evaluation only.\n"
        "- External validation not established.\n"
        "- Subgroup performance may vary.\n"
        "- Not intended for clinical diagnosis."

    )

DISPLAY_LABELS = {

    "Recieved Support":
        "Received Support",

    "Relationship with the in-laws":
        "Relationship with In-laws",

    "Depression during pregnancy (PHQ2)":
        "Depression During Pregnancy (PHQ-2)",

    "Relationship between father and newborn":
        "Relationship Between Father and Newborn",

    "Age of immediate older children":
        "Age of Immediate Older Children"

}


FORM_SECTIONS = [

    (
        "Relationships and Support",
        0,
        4
    ),

    (
        "Pregnancy and Wellbeing",
        4,
        9
    ),

    (
        "Personal and Family Background",
        9,
        15
    )

]


def widget_key(feature):

    return "ppd_input_" + feature


def reset_inputs(features):

    for feature in features:

        st.session_state[
            widget_key(feature)
        ] = None


def render_prediction_form(features, categories):

    st.subheader("Risk Prediction")

    st.write(

        "Complete all 15 fields and select Predict Risk "
        "to generate a model prediction."

    )

    st.caption(
        "All fields are required. No answers are "
        "selected automatically."
    )

    answers = {}


    with st.form(
        "ppd_prediction_form",
        clear_on_submit=False
    ):

        for section_title, start, end in FORM_SECTIONS:

            st.markdown(
                f"#### {section_title}"
            )

            section_features = features[start:end]

            for position in range(
                0,
                len(section_features),
                2
            ):

                columns = st.columns(2)

                for column, feature in zip(

                    columns,

                    section_features[
                        position:position + 2
                    ]

                ):

                    with column:

                        answers[feature] = st.selectbox(

                            label=DISPLAY_LABELS.get(
                                feature,
                                feature
                            ),

                            options=categories[feature],

                            index=None,

                            placeholder="Select an option",

                            key=widget_key(feature)

                        )


        st.divider()

        predict_column, reset_column = st.columns([3, 1])

        with predict_column:

            submitted = st.form_submit_button(

                "Predict Risk",

                type="primary",

                width="stretch"

            )

        with reset_column:

            reset_clicked = st.form_submit_button(

                "Reset",

                width="stretch",

                on_click=reset_inputs,

                args=(tuple(features),)

            )


    if reset_clicked:

        return None


    if not submitted:

        return None


    missing_fields = [

        feature

        for feature in features

        if answers.get(feature) is None

    ]


    if missing_fields:

        st.error(

            "Please complete all 15 fields before "
            "requesting a prediction."

        )

        return None


    return {

        feature: answers[feature]

        for feature in features

    }

def validate_prediction(result):

    class_id = result["class_id"]

    risk_level = result["risk_level"]

    scores = result["scores"]

    if class_id not in [0, 1, 2]:

        raise RuntimeError("Invalid predicted class.")

    if risk_level != RISK_NAMES[class_id]:

        raise RuntimeError("Risk mapping mismatch.")

    if set(scores) != set(RISK_NAMES):

        raise RuntimeError("Invalid probability labels.")

    values = [

        float(scores[name])

        for name in RISK_NAMES

    ]

    if not all(

        math.isfinite(value)
        and 0 <= value <= 1

        for value in values

    ):

        raise RuntimeError("Invalid model scores.")

    if not math.isclose(

        sum(values),

        1.0,

        abs_tol=1e-8,

        rel_tol=0

    ):

        raise RuntimeError("Invalid probability sum.")

    if values.index(max(values)) != class_id:

        raise RuntimeError("Prediction consistency failure.")


def render_prediction_result(result, engine, record):

    validate_prediction(result)

    risk_level = result["risk_level"]

    scores = result["scores"]

    st.divider()

    st.subheader("Prediction Result")

    st.caption("Result for the last submitted inputs")


    # Predicted risk category

    if risk_level == "Low Risk":

        st.info("Predicted Category: Low Risk")

    elif risk_level == "Medium Risk":

        st.warning("Predicted Category: Medium Risk")

    else:

        st.error("Predicted Category: High Risk")


    # All three class scores

    st.markdown("#### Model Scores")

    for risk_name in RISK_NAMES:

        probability = float(scores[risk_name])

        st.progress(

            probability,

            text=f"{risk_name}: {probability * 100:.2f}%"

        )


    st.caption(

        "Scores represent the model's estimated class "
        "probabilities, not clinically validated "
        "individual risk probabilities."

    )


    try:

        render_local_explanation(
            engine,
            record,
            result
        )

    except Exception:

        st.warning(
            "The prediction is available, but its "
            "feature explanation could not be generated."
        )


    # Responsible interpretation

    st.markdown("#### Important Information")

    st.write(

        "This prediction is an academic research output, "
        "not a medical diagnosis."

    )

    st.write(

        "A Low Risk prediction does not rule out "
        "postpartum depression. If you have concerns "
        "about your mental health, seek advice from "
        "a qualified healthcare professional."

    )




def render_local_explanation(engine, record, result):

    from ppd_explainability_v2 import explain_prediction

    import ppd_explainability_v2

    if Path(ppd_explainability_v2.__file__).resolve() != (
        ROOT / "ppd_explainability_v2.py"
    ):

        raise RuntimeError(
            "Unexpected explanation module location."
        )

    st.divider()

    st.subheader("Why This Prediction?")

    with st.spinner(
        "Calculating individual feature contributions..."
    ):

        explanation = explain_prediction(
            engine,
            record
        )

    risk = result["risk_level"]

    if explanation["risk_level"] != risk:

        raise RuntimeError(
            "Explanation category mismatch."
        )

    for name, probability in zip(
        RISK_NAMES,
        explanation["predicted_scores"]
    ):

        if not math.isclose(

            probability,

            result["scores"][name],

            abs_tol=1e-8,

            rel_tol=0

        ):

            raise RuntimeError(
                "Explanation prediction mismatch."
            )

    st.write(
        f"Explaining the model's **{risk}** prediction."
    )

    baseline = explanation["baseline_score"]

    predicted = explanation["predicted_score"]

    metric_columns = st.columns(3)

    metric_columns[0].metric(

        "Reference Score",

        f"{baseline * 100:.2f}%"

    )

    metric_columns[1].metric(

        "Predicted Class Score",

        f"{predicted * 100:.2f}%"

    )

    metric_columns[2].metric(

        "Total Contribution",

        f"{(predicted - baseline) * 100:+.2f} pp"

    )

    rows = []

    for item in explanation["contributions"]:

        feature = item["feature"]

        contribution = (
            float(item["contribution"]) * 100
        )

        if contribution > 0:

            direction = "Increases class score"

        elif contribution < 0:

            direction = "Decreases class score"

        else:

            direction = "No change"

        rows.append({

            "Feature": DISPLAY_LABELS.get(
                feature,
                feature
            ),

            "Selected Value": record[feature],

            "Contribution": contribution,

            "Direction": direction,

            "Absolute Contribution":
                abs(contribution)

        })

    chart_data = pd.DataFrame(rows).sort_values(

        "Absolute Contribution",

        ascending=False,

        kind="stable"

    )

    feature_order = chart_data["Feature"].tolist()

    chart = alt.Chart(chart_data).mark_bar(

        cornerRadiusEnd=3

    ).encode(

        x=alt.X(

            "Contribution:Q",

            title="Contribution (percentage points)"

        ),

        y=alt.Y(

            "Feature:N",

            sort=feature_order,

            title=None,

            axis=alt.Axis(labelLimit=320)

        ),

        color=alt.Color(

            "Direction:N",

            scale=alt.Scale(

                domain=[

                    "Increases class score",

                    "Decreases class score",

                    "No change"

                ],

                range=[

                    "#D97736",

                    "#318C91",

                    "#9CA3AF"

                ]

            ),

            legend=alt.Legend(

                title=None,

                orient="bottom"

            )

        ),

        tooltip=[

            alt.Tooltip("Feature:N"),

            alt.Tooltip("Selected Value:N"),

            alt.Tooltip(

                "Contribution:Q",

                title="Contribution (pp)",

                format="+.3f"

            ),

            alt.Tooltip("Direction:N")

        ]

    ).properties(

        height=440

    )

    zero_line = alt.Chart(

        pd.DataFrame({"zero": [0]})

    ).mark_rule(

        color="#808080"

    ).encode(

        x="zero:Q"

    )

    st.altair_chart(

        chart + zero_line,

        width="stretch"

    )

    st.caption(

        "Orange bars increase the predicted category's "
        "score; teal bars decrease it. Features are "
        "ranked by absolute contribution."

    )

    st.caption(

        "The explanation uses approximate permutation "
        "SHAP for the complete stacking ensemble, "
        "with 24 synthetic reference profiles and "
        "40 permutation paths."

    )

    st.caption(

        "The reference score is not population prevalence. "
        "Contributions depend on the synthetic background "
        "and do not establish medical causation."

    )


def main():

    render_header()


    # Load the verified standalone model

    try:

        with st.spinner(
            "Loading verified prediction model..."
        ):

            (
                engine,
                metadata,
                features,
                categories,
                metrics

            ) = load_bundle()

    except Exception:

        st.error(

            "The prediction system could not be loaded. "
            "Please contact the project administrator."

        )

        st.stop()


    # Single-page desktop layout

    information_column, prediction_column = st.columns(

        [1, 3],

        gap="large"

    )


    with information_column:

        render_information_panel(
            metadata,
            metrics
        )


    with prediction_column:

        record = render_prediction_form(

            features,

            categories

        )

        if record is not None:

            try:

                with st.spinner(
                    "Generating prediction..."
                ):

                    result = engine.predict(record)

                render_prediction_result(result, engine, record)

            except Exception:

                st.error(

                    "A prediction could not be generated. "
                    "Please review the inputs or contact "
                    "the project administrator."

                )

        else:

            st.caption(

                "The prediction result will appear here "
                "after all fields are completed."

            )


    # Footer

    st.divider()

    st.caption(

        "EEE 436 | Group 11 | Academic Research Prototype"

    )

    st.caption(

        "The application does not save submitted answers "
        "or prediction results to files or databases."

    )


if __name__ == "__main__":

    main()
