import logging

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False


def build_model(config):
    if config.model_type == "logreg":
        if config.early_stopping:
            logging.warning(
                "Early stopping is enabled in config, but LogisticRegression "
                "uses max_iter-based convergence here and has no validation-based "
                "early stopping in this pipeline."
            )
        base = LogisticRegression(max_iter=2000, C=config.model_c)

    elif config.model_type == "mlp":
        hidden = tuple([config.mlp_hidden_dim] * config.mlp_layers)
        base = MLPClassifier(
            hidden_layer_sizes=hidden,
            max_iter=config.mlp_max_iter,
            early_stopping=config.early_stopping,
            n_iter_no_change=config.early_stopping_patience,
            validation_fraction=config.early_stopping_validation_fraction,
            random_state=config.random_seed,
        )

    elif config.model_type == "mlp_joint":
        hidden = tuple([config.mlp_hidden_dim] * config.mlp_layers)
        clf = MLPClassifier(
            hidden_layer_sizes=hidden,
            max_iter=config.mlp_max_iter,
            early_stopping=config.early_stopping,
            n_iter_no_change=config.early_stopping_patience,
            validation_fraction=config.early_stopping_validation_fraction,
            random_state=config.random_seed,
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clf),
        ])

    elif config.model_type == "lightgbm":
        if not HAS_LGB:
            raise ImportError("Install lightgbm")
        if config.early_stopping:
            logging.warning(
                "Early stopping is enabled in config, but LightGBM early stopping "
                "is not wired through the current OneVsRestClassifier pipeline "
                "because it requires per-label eval sets."
            )

        base = lgb.LGBMClassifier(
            num_leaves=config.lgbm_num_leaves,
            learning_rate=config.lgbm_learning_rate,
            n_estimators=config.lgbm_n_estimators,
        )

    else:
        raise ValueError("Invalid model_type")

    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", OneVsRestClassifier(base))
    ])
