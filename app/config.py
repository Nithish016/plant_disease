import os

weather_api_key = "9d7cde1f6d07ec55650544be1631307e"
clerk_publishable_key = os.environ.get("CLERK_PUBLISHABLE_KEY", "pk_test_Y2xlcmsuZXhhbXBsZS5jb20k")
jwt_secret_key = os.environ.get("JWT_SECRET_KEY", "kisan-ai-jwt-2026-default-secret-change-in-prod")