import pandas as pd
import numpy as np
from typing import List, Dict, Optional
import logging
from sklearn.linear_model import LinearRegression
from sklearn.metrics.pairwise import cosine_similarity


logger = logging.getLogger(__name__)

class FeatureEngineer:
    """
    Comprehensive feature engineering for retail demand forecasting.
    
    This class teaches students the art and science of feature engineering,
    which is often more impactful than choosing sophisticated algorithms.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize with preprocessing configuration.
        
        Teaching point: Feature engineering parameters should be configurable
        to enable easy experimentation and hyperparameter tuning.
        """
        self.config = config
        self.lag_periods = config['lag_periods']
        self.rolling_windows = config['rolling_windows']
        self.seasonal_periods = config['seasonal_periods']
        
    def create_temporal_features(self, df: pd.DataFrame, datetime_col: str = 'dt') -> pd.DataFrame:
        """
        Create comprehensive time-based features.
        
        Teaching insight: Time-based features are crucial for retail forecasting
        because demand patterns are highly temporal (hourly, daily, weekly cycles).
        """
        df = df.copy()
        
        # Ensure datetime column is properly formatted
        df[datetime_col] = pd.to_datetime(df[datetime_col])
        
        logger.info("Creating temporal features...")
        
        # Basic temporal components
        # These capture different levels of seasonality
        df['hour'] = df[datetime_col].dt.hour
        df['day_of_week'] = df[datetime_col].dt.dayofweek  # 0=Monday, 6=Sunday
        df['day_of_month'] = df[datetime_col].dt.day
        df['month'] = df[datetime_col].dt.month
        df['quarter'] = df[datetime_col].dt.quarter
        df['week_of_year'] = df[datetime_col].dt.isocalendar().week
        
        # Cyclical encoding - This is a key teaching moment!
        # Linear encoding (hour=23, hour=0) suggests these times are very different
        # Cyclical encoding correctly represents that 23:00 and 01:00 are close
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        # Business-relevant time indicators
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        df['is_weekday'] = (df['day_of_week'] < 5).astype(int)
        
        # Retail-specific time periods (teaching: domain knowledge matters!)
        df['is_morning_rush'] = ((df['hour'] >= 7) & (df['hour'] <= 9)).astype(int)
        df['is_lunch_time'] = ((df['hour'] >= 11) & (df['hour'] <= 14)).astype(int)
        df['is_evening_rush'] = ((df['hour'] >= 17) & (df['hour'] <= 20)).astype(int)
        df['is_late_night'] = ((df['hour'] >= 22) | (df['hour'] <= 5)).astype(int)
        
        # Time since start of dataset (trend component)
        df['days_since_start'] = (df[datetime_col] - df[datetime_col].min()).dt.days
        df['hours_since_start'] = (df[datetime_col] - df[datetime_col].min()).dt.total_seconds() / 3600
        
        logger.info(f"Created {len([c for c in df.columns if c not in df.columns[:20]])} temporal features")
        return df
    
    def create_lag_features(self, df: pd.DataFrame, target_col: str = 'sale_amount') -> pd.DataFrame:
        """
        Create lagged versions of the target variable.
        
        Teaching concept: Lag features capture the autocorrelation in time series.
        They're essential because past sales often predict future sales.
        """
        df = df.copy()
        
        # Sort data properly for lag calculation
        df = df.sort_values(['store_id', 'product_id', 'dt']).reset_index(drop=True)
        
        logger.info(f"Creating lag features for periods: {self.lag_periods}")
        
        # Create lag features for each store-product combination
        for lag in self.lag_periods:
            lag_col = f'{target_col}_lag_{lag}'
            
            # Use groupby to ensure lags are calculated within each time series
            df[lag_col] = df.groupby(['store_id', 'product_id'])[target_col].shift(lag)
            
            # For educational purposes, let's also create lag features for stockout status
            if lag <= 7:  # Only short-term lags for stockout (memory constraints)
                stockout_lag_col = f'stockout_lag_{lag}'
                df[stockout_lag_col] = df.groupby(['store_id', 'product_id'])['hours_stock_status'].shift(lag)
        
        return df
    
    def create_rolling_features(self, df: pd.DataFrame, target_col: str = 'sale_amount') -> pd.DataFrame:
        """
        Create rolling statistics features.
        
        Teaching insight: Rolling features capture local trends and patterns.
        They help the model understand if demand is increasing, decreasing, or stable.
        """
        df = df.copy()
        df = df.sort_values(['store_id', 'product_id', 'dt']).reset_index(drop=True)
        
        logger.info(f"Creating rolling features for windows: {self.rolling_windows}")
        
        for window in self.rolling_windows:
            # Rolling mean (local average demand)
            df[f'{target_col}_rolling_mean_{window}'] = (
                df.groupby(['store_id', 'product_id'])[target_col]
                .rolling(window=window, min_periods=1)
                .mean()
                .reset_index(level=[0, 1], drop=True)
            )
            
            # Rolling standard deviation (demand volatility)
            df[f'{target_col}_rolling_std_{window}'] = (
                df.groupby(['store_id', 'product_id'])[target_col]
                .rolling(window=window, min_periods=1)
                .std()
                .fillna(0)  # Fill NaN with 0 for single observations
                .reset_index(level=[0, 1], drop=True)
            )
            
            # Rolling maximum (peak demand in window)
            df[f'{target_col}_rolling_max_{window}'] = (
                df.groupby(['store_id', 'product_id'])[target_col]
                .rolling(window=window, min_periods=1)
                .max()
                .reset_index(level=[0, 1], drop=True)
            )
            
            # Rolling median (robust central tendency)
            df[f'{target_col}_rolling_median_{window}'] = (
                df.groupby(['store_id', 'product_id'])[target_col]
                .rolling(window=window, min_periods=1)
                .median()
                .reset_index(level=[0, 1], drop=True)
            )
        
        return df
    
    def create_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features from categorical variables.
        
        Teaching point: Categorical features often contain rich information
        that needs to be extracted thoughtfully.
        """
        df = df.copy()
        
        logger.info("Creating categorical and interaction features...")
        
        # Store-level aggregations (store characteristics)
        store_stats = df.groupby('store_id').agg({
            'sale_amount': ['mean', 'std', 'max'],
            'product_id': 'nunique'  # Number of products per store
        }).round(2)
        
        store_stats.columns = ['store_avg_sales', 'store_sales_volatility', 'store_max_sales', 'store_product_count']
        df = df.merge(store_stats, on='store_id', how='left')
        
        # Product-level aggregations (product characteristics)
        product_stats = df.groupby('product_id').agg({
            'sale_amount': ['mean', 'std'],
            'store_id': 'nunique'  # Number of stores selling this product
        }).round(2)
        
        product_stats.columns = ['product_avg_sales', 'product_sales_volatility', 'product_store_count']
        df = df.merge(product_stats, on='product_id', how='left')
        
        # City-level features (regional effects)
        city_stats = df.groupby('city_id').agg({
            'sale_amount': 'mean',
            'hours_stock_status': 'mean'  # Average stock availability by city
        }).round(2)
        
        city_stats.columns = ['city_avg_sales', 'city_stock_availability']
        df = df.merge(city_stats, on='city_id', how='left')
        
        return df
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between important variables.
        
        Teaching concept: Sometimes the combination of features is more
        informative than individual features alone.
        """
        df = df.copy()
        
        logger.info("Creating interaction features...")
        
        # Weather-time interactions (weather effect varies by time)
        df['temp_hour_interaction'] = df['avg_temperature'] * df['hour']
        df['rain_weekend_interaction'] = df['precpt'] * df['is_weekend']
        
        # Promotion-time interactions (promotion effectiveness varies by time)
        df['discount_weekend'] = df['discount'] * df['is_weekend']
        df['discount_evening'] = df['discount'] * df['is_evening_rush']
        
        # Stock-time interactions
        df['stock_hour_interaction'] = df['hours_stock_status'] * df['hour']
        
        return df
    
    def add_time_feature(self, df: pd.DataFrame)-> pd.DataFrame:
        
        logger.info("Creating time features...")

        df = df.copy()
        df['dt'] = pd.to_datetime(df['dt'])

        df['hour'] = df['dt'].dt.hour
        df['day_of_week'] = df['dt'].dt.dayofweek
        df['month'] = df['dt'].dt.month

        #cyclical encoding
        df['hour_sin'] = np.sin(2 * np.pi * df['hour']/24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['dow_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['dow_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        # Interaction features
        df['hour_x_day'] = df['hour'] * df['day_of_week']
        df['hour_x_month'] = df['hour'] * df['month']

        logger.info("Added time-based features")
        
        return df
    
    def add_holday_features(self, df: pd.DataFrame, holiday_df: pd.DataFrame = None)-> pd.DataFrame:
        
        logger.info("Creating holiday features...")
        
        df = df.copy()
        df['dt'] = pd.to_datetime(df['dt'])
        df['date'] = df['dt'].dt.date

        # Basic holiday flag (if provided)
        if holiday_df is not None:
            holiday_df['date'] = pd.to_datetime(holiday_df['date']).dt.date
            df = df.merge(holiday_df, on='date', how='left')
            df['is_holiday'] = df['holiday_type'].notnull().astype(int)
        else:
            df['is_holiday'] = 0
            df['holiday_type'] = np.nan

        # Days before/after holiday
        df['days_to_next_holiday'] = np.nan
        df['days_since_last_holiday'] = np.nan

        if holiday_df is not None and not holiday_df.empty:
            holiday_dates = sorted(holiday_df['date'].unique())
            for i, row in df.iterrows():
                current_date = row['date']
                # days until next holiday
                next_hols = [d for d in holiday_dates if d > current_date]
                prev_hols = [d for d in holiday_dates if d < current_date]

                df.at[i, 'days_to_next_holiday'] = (next_hols[0] - current_date).days if next_hols else np.nan
                df.at[i, 'days_since_last_holiday'] = (current_date - prev_hols[-1]).days if prev_hols else np.nan

        # Pre/post holiday windows
        df['is_pre_holiday'] = df['days_to_next_holiday'].between(1, 2).astype(int)
        df['is_post_holiday'] = df['days_since_last_holiday'].between(1, 2).astype(int)

        logger.info("Added holiday-based features")
        return df
    
    def add_weather_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create weather-based features directly from existing columns in df.

        Expected columns:
            ['avg_temperature', 'precpt', 'avg_humidity', 'avg_wind_level', 'hour', 'day_of_week']

        Returns:
            DataFrame enriched with weather features
        """

        logger.info("Creating weather features...")

        df = df.copy()

        # Ensure datetime
        df['dt'] = pd.to_datetime(df['dt'])

        # Rename for clarity
        df.rename(columns={
            'precpt': 'precipitation',
            'avg_temperature': 'temperature',
            'avg_humidity': 'humidity',
            'avg_wind_level': 'wind_level'
        }, inplace=True)

        # --- Temperature categories ---
        df['temp_category'] = pd.cut(
            df['temperature'],
            bins=[-999, 5, 20, 30, 100],
            labels=['cold', 'mild', 'warm', 'hot']
        )

        # --- Precipitation intensity ---
        df['precip_intensity'] = pd.cut(
            df['precipitation'],
            bins=[-1, 0.1, 2.5, 10, 999],
            labels=['none', 'light', 'moderate', 'heavy']
        )

        # --- Humidity and wind categories ---
        df['humidity_level'] = pd.cut(
            df['humidity'],
            bins=[-1, 40, 60, 80, 101],
            labels=['low', 'medium', 'high', 'very_high']
        )

        df['wind_category'] = pd.cut(
            df['wind_level'],
            bins=[-1, 1, 3, 6, 20],
            labels=['calm', 'breeze', 'windy', 'storm']
        )

        # --- Weather change indicators (daily differences) ---
        df = df.sort_values(['store_id', 'dt'])
        df['temp_change_1d'] = df.groupby('store_id')['temperature'].diff(24)
        df['precip_change_1d'] = df.groupby('store_id')['precipitation'].diff(24)

        # --- Fill missing values ---
        weather_cols = ['temperature', 'precipitation', 'humidity', 'wind_level', 'temp_change_1d', 'precip_change_1d']
        df[weather_cols] = df[weather_cols].fillna(0)

        # --- One-hot encode categories ---
        df = pd.get_dummies(
            df,
            columns=['temp_category', 'precip_intensity', 'humidity_level', 'wind_category'],
            prefix=['temp', 'rain', 'humid', 'wind']
        )

        # --- Weather-time interaction features ---
        df['is_hot_afternoon'] = ((df['temperature'] > 28) & (df['hour'].between(12, 18))).astype(int)
        df['is_rainy_morning'] = ((df['precipitation'] > 2.5) & (df['hour'].between(6, 11))).astype(int)
        df['is_hot_weekend'] = ((df['temperature'] > 28) & (df['day_of_week'] >= 5)).astype(int)
        df['is_windy_evening'] = ((df['wind_level'] > 3) & (df['hour'].between(18, 23))).astype(int)

        return df
        
    def add_promotion_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create features describing discount and promotion activity.
        
        Args:
            df: DataFrame with ['store_id', 'product_id', 'dt', 'discount', 'category_id']
        
        Returns:
            DataFrame with promotion-related features
        """

        logger.info("Creating promotion features...")

        df = df.copy()
        df['discount'] = df['discount'].fillna(0)

        # Discount magnitude categories
        df['discount_level'] = pd.cut(
            df['discount'],
            bins=[-1, 0, 10, 30, 100],
            labels=['none', 'small', 'medium', 'large']
        )

        # Discount change indicators
        df['prev_discount'] = df.groupby(['store_id', 'product_id'])['discount'].shift(1)
        df['discount_change'] = df['discount'] - df['prev_discount']
        df['new_promo'] = ((df['prev_discount'] == 0) & (df['discount'] > 0)).astype(int)
        df['ending_promo'] = ((df['prev_discount'] > 0) & (df['discount'] == 0)).astype(int)

        # Competitive promotion: average discount across category or store
        df['store_avg_discount'] = df.groupby(['store_id', 'dt'])['discount'].transform('mean')
        df['category_avg_discount'] = df.groupby(['second_category_id', 'dt'])['discount'].transform('mean')

        # Promotion-Time interactions
        df['promo_weekend'] = ((df['discount'] > 0) & (df['day_of_week'] >= 5)).astype(int)
        df['promo_morning'] = ((df['discount'] > 0) & (df['hour'] < 12)).astype(int)
        df['promo_afternoon'] = ((df['discount'] > 0) & (df['hour'].between(12, 18))).astype(int)

        # Weather-promotion interaction (if weather features exist)
        if 'precipitation' in df.columns:
            df['promo_rainy'] = ((df['discount'] > 0) & (df['precipitation'] > 1.0)).astype(int)

        # Fill missing and encode
        num_cols = df.select_dtypes(include=['number']).columns
        df[num_cols] = df[num_cols].fillna(0)
        df = pd.get_dummies(df, columns=['discount_level'], prefix='promo')

        return df
    
    def add_store_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create store-level business features:
        - Store size proxies
        - Store performance
        - Stockout frequency
        - (Optional) Geographic clustering

        Args:
            df: DataFrame with ['store_id', 'product_id', 'dt', 'sale_amount', 'stock_amount']

        Returns:
            DataFrame with store-level features joined
        """

        logger.info("Creating store features...")

        df = df.copy()
        
        # --- Store size proxy: number of unique products ---
        store_size = (
            df.groupby('store_id')['product_id']
            .nunique()
            .rename('n_unique_products')
            .reset_index()
        )

        # --- Store performance: total and average sales ---
        store_sales = (
            df.groupby('store_id')['sale_amount']
            .agg(total_sales='sum', avg_sales='mean')
            .reset_index()
        )

        # --- Stockout frequency ---
        if 'stock_amount' in df.columns:
            stockout_freq = (
                df.groupby('store_id')['stock_amount']
                .apply(lambda x: (x == 0).mean())
                .rename('stockout_rate')
                .reset_index()
            )
        else:
            stockout_freq = pd.DataFrame({'store_id': df['store_id'].unique(), 'stockout_rate': 0})

        # Merge all
        store_features = store_size.merge(store_sales, on='store_id', how='left')
        store_features = store_features.merge(stockout_freq, on='store_id', how='left')

        # Normalize or log-transform large values
        store_features['log_total_sales'] = np.log1p(store_features['total_sales'])
        store_features['log_avg_sales'] = np.log1p(store_features['avg_sales'])

        # --- Geographic clustering (optional, if you have lat/lon or region info) ---
        if {'latitude', 'longitude'}.issubset(df.columns):
            from sklearn.cluster import KMeans
            coords = df[['store_id', 'latitude', 'longitude']].drop_duplicates()
            kmeans = KMeans(n_clusters=5, random_state=42)
            coords['store_cluster'] = kmeans.fit_predict(coords[['latitude', 'longitude']])
            store_features = store_features.merge(coords[['store_id', 'store_cluster']], on='store_id', how='left')
        else:
            store_features['store_cluster'] = -1  # placeholder

        # Merge store-level features back to main df
        df = df.merge(store_features, on='store_id', how='left')

        return df
    
    def add_product_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create product-level features capturing:
        - Popularity
        - Lifecycle stage
        - Substitutability
        - Product velocity

        Args:
            df: DataFrame with ['product_id', 'category_id', 'dt', 'sale_amount']

        Returns:
            DataFrame with product-level features joined
        """

        logger.info("Creating product features...")

        df = df.copy()

        # --- Product popularity ---
        product_popularity = (
            df.groupby('product_id')['sale_amount']
            .sum()
            .rank(ascending=False)
            .rename('product_popularity_rank')
            .reset_index()
        )
        product_popularity['popularity_score'] = 1 / product_popularity['product_popularity_rank']

        # --- Product lifecycle (based on first and last sale dates) ---
        lifecycle = (
            df.groupby('product_id')['dt']
            .agg(first_sale='min', last_sale='max')
            .reset_index()
        )
        lifecycle['product_age_days'] = (lifecycle['last_sale'] - lifecycle['first_sale']).dt.days
        lifecycle['lifecycle_stage'] = pd.cut(
            lifecycle['product_age_days'],
            bins=[-1, 30, 180, 365, 9999],
            labels=['new', 'growing', 'mature', 'declining']
        )

        # --- Product velocity: average sales per active day ---
        daily_sales = (
            df.groupby(['product_id', 'dt'])['sale_amount']
            .sum()
            .reset_index()
        )
        velocity = (
            daily_sales.groupby('product_id')['sale_amount']
            .mean()
            .rename('product_velocity')
            .reset_index()
        )

        # --- Merge all ---
        product_features = product_popularity.merge(lifecycle, on='product_id', how='left')
        product_features = product_features.merge(velocity, on='product_id', how='left')

        # --- Optional: Substitutability (correlation with similar products) ---
        if 'category_id' in df.columns:
            category_corr = (
                df.groupby(['category_id', 'product_id'])['sale_amount']
                .mean()
                .groupby('category_id')
                .rank(pct=True)
                .rename('substitutability_index')
                .reset_index()
            )
            product_features = product_features.merge(category_corr, on='product_id', how='left')

        # Merge back
        df = df.merge(product_features, on='product_id', how='left')

        return df
    
    def add_market_basket_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create market basket features that model relationships between products.

        This version auto-detects category hierarchy columns
        like 'first_category_id', 'second_category_id', or 'third_category_id'.

        Features:
        - Category-level demand spillovers
        - Complementary product indicators
        - Product similarity (cosine-based)
        """

        logger.info("Creating market-basket features...")

        df = df.copy()

        #  1. Detect available category column
        possible_cat_cols = ['category_id', 'first_category_id', 'second_category_id', 'third_category_id']
        cat_col = next((c for c in possible_cat_cols if c in df.columns), None)

        if cat_col is None:
            print("No category column found — skipping category-based features.")
            df['category_sales_24h'] = np.nan
            df['similar_product_avg_sales'] = np.nan
            return df

        # --- 2. Category-level demand spillovers ---
        try:
            cat_sales = (
                df.groupby(['store_id', cat_col, 'dt'])['sale_amount']
                .sum()
                .groupby(['store_id', cat_col])
                .rolling(window=24, min_periods=1)
                .mean()
                .reset_index(level=[0,1], drop=True)
            )
            df['category_sales_24h'] = cat_sales.values
        except Exception as e:
            print(f"Could not compute category-level rolling mean: {e}")
            df['category_sales_24h'] = np.nan

        # --- 3. Simple product similarity feature ---
        try:
            sales_matrix = (
                df.pivot_table(index='product_id', columns='store_id', values='sale_amount', aggfunc='mean')
                .fillna(0)
            )

            similarity_matrix = pd.DataFrame(
                cosine_similarity(sales_matrix),
                index=sales_matrix.index,
                columns=sales_matrix.index
            )

            # Compute mean sales of top-3 similar products
            def top_similar_sales(pid):
                if pid not in similarity_matrix.index:
                    return np.nan
                top_ids = (
                    similarity_matrix.loc[pid]
                    .sort_values(ascending=False)
                    .iloc[1:4]
                    .index
                )
                return df[df['product_id'].isin(top_ids)]['sale_amount'].mean()

            df['similar_product_avg_sales'] = df['product_id'].apply(top_similar_sales)
        except Exception as e:
            print(f"Could not compute similarity features: {e}")
            df['similar_product_avg_sales'] = np.nan

        return df
    
    def add_spatial_and_hierarchical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create spatial and hierarchical features:
        - City-level and category-level aggregations
        - Hierarchical ratios (store vs. city vs. category)
        - Cannibalization indicators between similar products

        Automatically detects category hierarchy columns.
        """

        logger.info("Creating spatial and hierarchical features...")

        df = df.copy()

        # --- Detect available hierarchy columns ---
        hierarchy_cols = [c for c in ['first_category_id', 'second_category_id', 'third_category_id'] if c in df.columns]
        city_col = 'city_id' if 'city_id' in df.columns else None

        if not hierarchy_cols:
            print("No category hierarchy columns found.")
            return df

        # --- 1. City-level demand ---
        if city_col:
            city_sales = df.groupby(city_col)['sale_amount'].transform('sum')
            df['city_sales_total'] = city_sales
        else:
            print("No 'city_id' column — skipping city-level features.")
            df['city_sales_total'] = np.nan

        # --- 2. Category-level aggregations ---
        for cat_col in hierarchy_cols:
            col_name = f"{cat_col}_sales_total"
            try:
                df[col_name] = df.groupby(cat_col)['sale_amount'].transform('sum')
            except Exception as e:
                print(f"Could not compute {col_name}: {e}")
                df[col_name] = np.nan

        # --- 3. Store-category hierarchical ratio ---
        if 'store_id' in df.columns:
            for cat_col in hierarchy_cols:
                col_name = f"{cat_col}_sales_total"
                if col_name in df.columns:
                    df[f'store_to_{cat_col}_sales_ratio'] = (
                        df.groupby(['store_id', cat_col])['sale_amount'].transform('sum') /
                        df[col_name]
                    )
        else:
            print("No 'store_id' column — skipping store-level ratios.")

        # --- 4. Cannibalization proxy ---
        # Cannibalization = products in same category competing for limited sales
        try:
            for cat_col in hierarchy_cols:
                avg_sales_same_cat = df.groupby(cat_col)['sale_amount'].transform('mean')
                df[f'{cat_col}_cannibalization_index'] = df['sale_amount'] / (avg_sales_same_cat + 1e-5)
        except Exception as e:
            print(f"Could not compute cannibalization: {e}")

        return df
    
    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps in the correct order.
        
        Teaching point: Feature engineering pipeline order matters!
        Some features depend on others being created first.
        """
        logger.info("Starting comprehensive feature engineering pipeline...")
        
        original_cols = len(df.columns)
        
        # Step 1: Temporal features (these don't depend on other features)
        df = self.create_temporal_features(df)
        
        # Step 2: Categorical features (these create new base features)
        ## df = self.create_categorical_features(df)
        
        # Step 3: Lag features (these depend on having clean temporal data)
        df = self.create_lag_features(df)
        
        # Step 4: Rolling features (these depend on temporal ordering)
        df = self.create_rolling_features(df)
        
        # Step 5: Interaction features (these depend on base features existing)
        df = self.create_interaction_features(df)
        
        # Step 6: Time, Holiday, promotion,store, product, market-basket, spatial and hierarchial features
        df = self.add_time_feature(df)
        df = self.add_holday_features(df)
        df = self.add_promotion_features(df)
        df = self.add_store_features(df)
        df = self.add_product_features(df)
        # df = self.add_market_basket_features(df) #running more than 10m
        df = self.add_spatial_and_hierarchical_features(df)
        df = self.add_weather_features(df)



        # Step 7: 

        final_cols = len(df.columns)
        logger.info(f"Feature engineering complete: {original_cols} → {final_cols} features (+{final_cols - original_cols})")
        
        return df
    