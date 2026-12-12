"""Hopsworks helpers (shared by all scripts)."""
import os

import hopsworks
from dotenv import load_dotenv

load_dotenv()

FG_NAME = "weather_features"
FG_VERSION = 3  # v2 mein humidity/wind_deg/aqi galti se bigint ban gaye the; v3 mein sab float


def get_fs():
    project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
    return project.get_feature_store()


def get_fg(fs):
    return fs.get_or_create_feature_group(
        name=FG_NAME,
        version=FG_VERSION,
        primary_key=["timestamp"],
        event_time="timestamp",
        stream=True,  # data Kafka ke raste jata hai (laptop/GitHub se seedha HDFS write nahi hota)
        description="Hourly Karachi weather + AQI: observations, features and 24h-ahead targets",
    )