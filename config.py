# config.py
import os

class Config:
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-2024'
    DATABASE = 'clinical_ai.db'
    
    # Knowledge base settings
    PHARMGKB_ACCESS_DATE = '2024-01-01'
    CPIC_VERSION = 'v2.0'
    
    # AI model settings
    MODEL_CONFIDENCE_THRESHOLD = 0.7
    MAX_RECOMMENDATIONS = 5
    
    # Privacy settings
    DIFFERENTIAL_PRIVACY_EPSILON = 1.0
    FEDERATED_LEARNING_ROUNDS = 10

class DevelopmentConfig(Config):
    DEBUG = True
    TESTING = False

class ProductionConfig(Config):
    DEBUG = False
    TESTING = False

config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}
