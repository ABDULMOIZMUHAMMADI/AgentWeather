"""Hopsworks helpers (shared by all scripts)."""
import os

import hopsworks
from dotenv import load_dotenv

load_dotenv()

FG_NAME = "weather_features"
FG_VERSION = 3  # in v2 humidity/wind_deg/aqi became bigint by mistake; in v3 everything is float


def get_fs():
    project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    return project.get_feature_store()


def get_fg(fs):
    return fs.get_or_create_feature_group(
        name=FG_NAME,
        version=FG_VERSION,
        primary_key=["timestamp"],
        event_time="timestamp",
        stream=True,  # data goes through Kafka (a direct HDFS write from a laptop/GitHub does not work)
        description="Hourly Karachi weather + AQI: observations, features and 24h-ahead targets",
    )