# SPDX-License-Identifier: LicenseRef-MITNC-1.1
# Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE

import mlflow
from langchain.agents import initialize_agent, Tool
from langchain_huggingface import HuggingFaceEndpoint
import torch
from sklearn.metrics import accuracy_score
from scipy.stats import ks_2samp
import numpy as np
import os
import dotenv

# Load environment variables
dotenv.load_dotenv()

# Initialize LLM for agentic workflows (make sure you have access to this model on Hugging Face)
llm = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B",
    huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_API_TOKEN")
)

# -----------------------
# Tools for Monitoring & Adaptation
# -----------------------
def detect_drift(model, new_data, old_data):
    """Detect data drift using KS-test."""
    old_preds = model(old_data).argmax(dim=1).detach().numpy()
    new_preds = model(new_data).argmax(dim=1).detach().numpy()
    stat, p = ks_2samp(old_preds, new_preds)
    return p < 0.05  # Drift if p < 0.05

def retrain_model(model, data, labels):
    """Retrain model using PyTorch."""
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(5):  # Simplified training loop
        preds = model(data)
        loss = loss_fn(preds, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model

def assess_risk(metrics):
    """Security Agent: Evaluate risks (simplified)."""
    bias_score = abs(metrics['accuracy'] - metrics['historical_accuracy'])
    return bias_score > 0.10 # Risk threshold

tools = [
    Tool(name="DriftDetector", func=detect_drift, description="Detects data drift using KS-test"),
    Tool(name="Retrainer", func=retrain_model, description="Retrains model with new data"),
    Tool(name="RiskAssessor", func=assess_risk, description="Evaluates model risks")
]

# -----------------------
# Initialize Agent (LangChain)
# -----------------------
agent = initialize_agent(
    tools,
    llm,
    agent_type="zero-shot-react-description",
    max_iterations=10,
    verbose=True
)

# -----------------------
# MLOps pipeline with MLflow
# -----------------------
with mlflow.start_run():
    # Dummy model & data
    model = torch.nn.Linear(10, 2)  # simple model for demonstration
    old_data = torch.tensor(np.random.rand(100, 10), dtype=torch.float32)
    new_data = torch.tensor(np.random.rand(100, 10) + 0.5, dtype=torch.float32)  # simulated drift
    labels = torch.zeros(100, dtype=torch.long)  # fake labels for retraining
    
    # Compute metrics
    metrics = {
        'accuracy': accuracy_score(model(old_data).argmax(dim=1), labels),
        'historical_accuracy': 0.85
    }

    # -------- Deterministic pipeline (guaranteed MLflow response) --------
    drift = detect_drift(model, new_data, old_data)
    if drift:
        risk = assess_risk(metrics)
        if not risk:
            retrained_model = retrain_model(model, new_data, labels)
            mlflow.pytorch.log_model(retrained_model, "retrained_model")
            deterministic_response = "✅ Drift detected. Retrained model safely."
        else:
            deterministic_response = "⚠ Drift detected, but retraining skipped due to high risk."
    else:
        deterministic_response = "No drift detected."
    
    # Log deterministic result
    mlflow.log_param("deterministic_agent_response", deterministic_response)

    # -------- LLM agent attempt (may timeout/limit) --------
    try:
        response = agent.invoke(
            "Check for drift in model with new_data and old_data. "
            "If drift, assess risk and retrain if safe."
        )
        mlflow.log_param("llm_agent_response", response)
    except Exception as e:
        mlflow.log_param("llm_agent_response_error", str(e))

    # Log metrics
    mlflow.log_metrics(metrics)

    print("Deterministic pipeline result:", deterministic_response)