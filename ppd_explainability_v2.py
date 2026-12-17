import numpy as np

RISK_NAMES = (
    "Low Risk",
    "Medium Risk",
    "High Risk"
)

BACKGROUND_SIZE = 24
BACKGROUND_SEED = 42
PERMUTATION_PAIRS = 20
PERMUTATION_SEED = 43
ADDITIVITY_TOLERANCE = 1e-6


def predict_scores(engine, matrix):

    records = [

        dict(zip(engine.features, row))

        for row in matrix.tolist()

    ]

    predictions = engine.predict_many(records)

    probabilities = np.asarray([

        [
            result["scores"][risk]
            for risk in RISK_NAMES
        ]

        for result in predictions

    ], dtype=float)

    if probabilities.shape != (len(records), 3):

        raise RuntimeError(
            "Unexpected probability dimensions."
        )

    if not np.isfinite(probabilities).all():

        raise RuntimeError(
            "Invalid model probabilities."
        )

    return probabilities


def make_background(engine):

    rng = np.random.default_rng(BACKGROUND_SEED)

    background = np.column_stack([

        rng.choice(

            sorted(engine.allowed_categories[feature]),

            size=BACKGROUND_SIZE

        )

        for feature in engine.features

    ]).astype(object)

    return background


def explain_prediction(
    engine,
    record,
    permutation_seed=PERMUTATION_SEED
):

    engine.validate_input(record)

    features = list(engine.features)

    n_features = len(features)

    if n_features != 15:

        raise RuntimeError(
            "Unexpected feature count."
        )

    prediction = engine.predict(record)

    risk = prediction["risk_level"]

    class_index = RISK_NAMES.index(risk)

    target = np.asarray([

        record[feature]

        for feature in features

    ], dtype=object)

    background = make_background(engine)

    rng = np.random.default_rng(
        permutation_seed
    )

    orders = []

    for _ in range(PERMUTATION_PAIRS):

        order = rng.permutation(n_features)

        orders.append(order)

        orders.append(order[::-1].copy())


    # Construct feature coalitions

    paths = []

    for order in orders:

        current = background.copy()

        states = [current.copy()]

        for feature_index in order:

            current[:, feature_index] = (
                target[feature_index]
            )

            states.append(current.copy())

        paths.append(np.stack(states))


    # Evaluate the complete stacking ensemble

    paths = np.stack(paths)

    probabilities = predict_scores(

        engine,

        paths.reshape(-1, n_features)

    ).reshape(

        len(orders),

        n_features + 1,

        BACKGROUND_SIZE,

        3

    )


    # Marginal contributions along each path

    differences = np.diff(

        probabilities,

        axis=1

    ).mean(axis=2)

    contributions = np.zeros(

        (n_features, 3),

        dtype=float

    )

    for order, difference in zip(

        orders,

        differences

    ):

        contributions[order] += difference

    contributions /= len(orders)


    # Independent reference probabilities

    baseline = predict_scores(

        engine,

        background

    ).mean(axis=0)

    predicted = np.asarray([

        prediction["scores"][name]

        for name in RISK_NAMES

    ], dtype=float)


    # SHAP additivity verification

    reconstructed = (

        baseline

        + contributions.sum(axis=0)

    )

    max_error = float(

        np.max(

            np.abs(
                reconstructed - predicted
            )

        )

    )

    if not np.isfinite(contributions).all():

        raise RuntimeError(
            "Non-finite feature contributions."
        )

    if max_error > ADDITIVITY_TOLERANCE:

        raise RuntimeError(
            "SHAP additivity verification failed."
        )


    return {

        "risk_level": risk,

        "features": features,

        "baseline_scores": baseline.tolist(),

        "predicted_scores": predicted.tolist(),

        "all_class_contributions":
            contributions.tolist(),

        "baseline_score":
            float(baseline[class_index]),

        "predicted_score":
            float(predicted[class_index]),

        "contributions": [

            {

                "feature": feature,

                "contribution": float(
                    contributions[i, class_index]
                )

            }

            for i, feature in enumerate(features)

        ],

        "maximum_additivity_error": max_error,

        "background_size": BACKGROUND_SIZE,

        "permutation_count": len(orders),

        "method":
            "Approximate permutation SHAP"

    }
