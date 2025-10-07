from xgboost import XGBRegressor
from typing import Dict, Optional
from ..base_model import BaseForecastingModel
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer
import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)

class XGBoostForecastModel(BaseForecastingModel):
    def __init__(self, config: Optional[Dict] = None):
        default_config = {
            "objective": "reg:squarederror",
            "learning_rate": 0.05,
            "max_depth": 6,
            "n_estimators": 300,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
        }

        super().__init__(model_name="XGBoostForecastModel", config=config)
        self.model = XGBRegressor(**self.config)
        self.scaler = StandardScaler()
        if config:
            default_config.update(config)
        self.config = default_config

        self.use_scaling = self.config.get("use_scaling", True)
        self.scaling_method = self.config.get("scaling_method", "standard")
        self.handle_missing = self.config.get("handle_missing", True)

        self.scaler = None
        self.imputer = None

        self.model = XGBRegressor(
            n_estimators=self.config.get("n_estimators", 500),
            learning_rate=self.config.get("learning_rate", 0.05),
            max_depth=self.config.get("max_depth", 8),
            subsample=self.config.get("subsample", 0.8),
            colsample_bytree=self.config.get("colsample_bytree", 0.8),
            objective=self.config.get("objective", "reg:squarederror"),
            reg_lambda=self.config.get("reg_lambda", 1.0),
            reg_alpha=self.config.get("reg_alpha", 0.1),
            min_child_weight=self.config.get("min_child_weight", 5),
            random_state=self.config.get("random_state", 42),
            n_jobs=-1
        )

    def _prepare_features(self, X: pd.DataFrame, is_training: bool = False) -> np.ndarray:
        """
        Prepare features for modeling: handle missing values and optionally scale.
        """
        X_processed = X.copy()

        # Step 1: Handle missing values
        if self.handle_missing:
            if is_training:
                self.imputer = SimpleImputer(strategy="median")
                X_processed = pd.DataFrame(
                    self.imputer.fit_transform(X_processed),
                    columns=X_processed.columns,
                    index=X_processed.index
                )
            else:
                if self.imputer is None:
                    raise ValueError("Imputer not fitted. Ensure the model is trained first.")
                X_processed = pd.DataFrame(
                    self.imputer.transform(X_processed),
                    columns=X_processed.columns,
                    index=X_processed.index
                )

        # Step 2: Feature scaling (optional)
        if self.use_scaling:
            if is_training:
                if self.scaling_method == "standard":
                    self.scaler = StandardScaler()
                elif self.scaling_method == "robust":
                    self.scaler = RobustScaler()
                else:
                    raise ValueError(f"Unknown scaling method: {self.scaling_method}")
                X_scaled = self.scaler.fit_transform(X_processed)
            else:
                if self.scaler is None:
                    raise ValueError("Scaler not fitted. Ensure the model is trained first.")
                X_scaled = self.scaler.transform(X_processed)
        else:
            X_scaled = X_processed.values

        return X_scaled

    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs):
        """
        Fit the XGBoost model with preprocessing and validation.
        """
        self.validate_input(X, y)
        self.feature_names = X.columns.tolist()

        # Use only numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        X_numeric = X[numeric_cols]

        if len(numeric_cols) < len(X.columns):
            dropped_cols = set(X.columns) - set(numeric_cols)
            logger.warning(f"Dropped non-numeric columns: {list(dropped_cols)}")
            self.feature_names = numeric_cols.tolist()

        logger.info(f"Fitting {self.model_name} with {len(self.feature_names)} features...")

        # Preprocess training data
        X_processed = self._prepare_features(X_numeric, is_training=True)
        X_processed = np.nan_to_num(X_processed, nan=0.0, posinf=1e10, neginf=-1e10)

        # Fit model
        self.model.fit(X_processed, y)
        self.is_fitted = True

        # Store basic training stats
        train_score = self.model.score(X_processed, y)
        self.training_history["train_r2"] = train_score
        self.training_history["n_features"] = X_processed.shape[1]
        self.training_history["n_samples"] = X_processed.shape[0]

        logger.info(f"Training completed. R² score: {train_score:.4f}")
        return self

    def predict(self, X: pd.DataFrame, **kwargs) -> np.ndarray:
        """
        Generate predictions with consistent preprocessing.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before prediction")

        X_features = X[self.feature_names]
        X_processed = self._prepare_features(X_features, is_training=False)
        X_processed = np.nan_to_num(X_processed, nan=0.0, posinf=1e10, neginf=-1e10)

        predictions = self.model.predict(X_processed)
        predictions = np.maximum(predictions, 0)  # Demand should be non-negative
        return predictions

    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance from the trained XGBoost model.
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted to get feature importance")

        importance_values = self.model.feature_importances_
        return dict(zip(self.feature_names, importance_values))    