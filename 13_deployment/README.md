# Model Deployment Starter

This example serves the saved customer-churn scikit-learn pipeline through FastAPI.

1. Train the model first: python projects/05_customer_churn/train.py
2. Install API dependencies: pip install fastapi uvicorn
3. Start the server: uvicorn 13_deployment.app:app --reload
4. Open http://127.0.0.1:8000/docs and send a JSON request.

The API loads a trusted local model artifact. Never load untrusted pickle/joblib files. Add authentication, input validation, rate limiting, monitoring, logging, and privacy controls before production use.
